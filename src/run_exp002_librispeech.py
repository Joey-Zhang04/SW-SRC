"""EXP-002: Real-Speech Multi-ASR Corpus-WER Selective Risk Control on LibriSpeech.

Protocol:
- Streams 2,000 real speaker-disjoint utterances from openslr/librispeech_asr
  (500 each from dev-clean, dev-other, test-clean, test-other; max 15 utterances/speaker
  to maximize unique speaker diversity ~140+ speakers).
- Single-SNR-per-utterance AWGN assignment from {clean, 15dB, 10dB, 5dB} (ZERO duplicates).
- Strict speaker-grouped 3-way split: D_fit (25%) perp D_cal (40%) perp D_test (35%).
- Decodes all 2,000 utterances with 4 real open ASR models on MPS/CUDA:
  1. openai/whisper-tiny.en
  2. openai/whisper-base.en
  3. openai/whisper-small.en
  4. facebook/wav2vec2-base-960h
- Evaluates SW-SRC (Betting-FST), Speaker-Cluster Betting-FST, Maurer-Pontil+Bonferroni,
  Maurer-Pontil+FST, Hoeffding+FST, Studentized+FST, Plug-In cWER, Clipped [0,1] CRC,
  Utterance SCRC, Non-Monotone CRC, Uncalibrated Accept-All across alpha in {0.05, 0.08, 0.10, 0.15}.
- Runs matched-feature ablations (rho_hat vs u_hat vs avg_logprob vs -decoder_entropy)
  under identical Betting-FST with 1,000-resample speaker-clustered bootstrap CIs.
- Runs SNR/subset/length subgroup disparity audit and logs qualitative Whisper hallucinations.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.asr_decoder import add_awgn, decode_dataset_with_model
from src.sw_src_core import (
    MatchedFeatureScorers,
    build_dfit_fst_grid,
    calibrate_clipped_crc,
    calibrate_cluster_betting_fst,
    calibrate_hoeffding_fst,
    calibrate_maurer_pontil,
    calibrate_nonmonotone_crc,
    calibrate_plugin_cwer,
    calibrate_studentized_fst,
    calibrate_sw_src_betting_fst,
    calibrate_utterance_scrc,
    compute_corpus_metrics,
    normalize_text,
    speaker_clustered_bootstrap,
)

MODELS = [
    ("whisper-tiny.en", "openai/whisper-tiny.en", 32),
    ("whisper-base.en", "openai/whisper-base.en", 24),
    ("whisper-small.en", "openai/whisper-small.en", 16),
    ("wav2vec2-base-960h", "facebook/wav2vec2-base-960h", 16),
]

ALPHAS = [0.05, 0.08, 0.10, 0.15]
DELTA = 0.05
SNR_LEVELS = ["clean", "15dB", "10dB", "5dB"]


def load_librispeech_balanced(
    per_subset: int = 500,
    max_per_speaker: int = 15,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
    """Stream 2,000 speaker-diverse utterances across dev/test clean/other with single-SNR assignment."""
    subsets = [
        ("clean", "validation", "dev-clean"),
        ("other", "validation", "dev-other"),
        ("clean", "test", "test-clean"),
        ("other", "test", "test-other"),
    ]
    samples: List[Dict[str, Any]] = []
    wavs: List[np.ndarray] = []
    seen_ids = set()
    rng = np.random.default_rng(seed)

    for cfg, split, label in subsets:
        print(f"[DATA] Streaming openslr/librispeech_asr ({cfg}/{split} -> {label}, target={per_subset})...")
        ds = load_dataset(
            "openslr/librispeech_asr", cfg, split=split, streaming=True
        ).cast_column("audio", Audio(decode=False))

        spk_counts: Counter = Counter()
        sub_samples: List[Dict[str, Any]] = []
        sub_wavs: List[np.ndarray] = []

        for ex in ds:
            utt_id = str(ex["id"])
            if utt_id in seen_ids:
                continue
            spk = f"{label}:{ex['speaker_id']}"
            if spk_counts[spk] >= max_per_speaker:
                continue
            ref_text = str(ex["text"])
            if len(normalize_text(ref_text)) < 1:
                continue

            wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000:
                raise ValueError(f"Expected 16kHz LibriSpeech audio, got {sr}")
            # Skip ultra-long >29.5s segments (Whisper 30s window)
            if len(wav) > int(29.5 * 16000):
                continue

            seen_ids.add(utt_id)
            spk_counts[spk] += 1
            sub_samples.append({
                "utt_id": utt_id,
                "speaker_id": spk,
                "raw_speaker_id": str(ex["speaker_id"]),
                "subset": label,
                "ref_text": ref_text,
            })
            sub_wavs.append(wav)
            if len(sub_samples) >= per_subset:
                break

        # Assign single AWGN SNR per utterance (balanced cyclic assignment after seeded shuffle)
        order = rng.permutation(len(sub_samples))
        for rank, idx in enumerate(order):
            snr_label = SNR_LEVELS[rank % len(SNR_LEVELS)]
            sub_samples[idx]["snr_label"] = snr_label
            sub_wavs[idx] = add_awgn(sub_wavs[idx], snr_label, seed=seed + len(samples) + int(idx) * 17)

        print(f"  -> Loaded {len(sub_samples)} utts from {label} across {len(spk_counts)} unique speakers.")
        samples.extend(sub_samples)
        wavs.extend(sub_wavs)

    return samples, wavs


def speaker_grouped_3way_split(
    records: List[Dict[str, Any]],
    seed: int = 42,
    fit_frac: float = 0.25,
    cal_frac: float = 0.40,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified by subset, strictly disjoint by raw_speaker_id across D_fit, D_cal, D_test."""
    rng = np.random.default_rng(seed)
    # Group by subset -> speaker_id (using raw speaker id for global speaker disjointness)
    subset_spks: Dict[str, List[str]] = defaultdict(list)
    spk_to_subset: Dict[str, str] = {}
    for r in records:
        raw_spk = r["speaker_id"].split(":")[-1]
        if raw_spk not in spk_to_subset:
            spk_to_subset[raw_spk] = r["subset"]
            subset_spks[r["subset"]].append(raw_spk)

    fit_spks, cal_spks, test_spks = set(), set(), set()
    for sub, spk_list in sorted(subset_spks.items()):
        arr = np.array(sorted(spk_list))
        perm = rng.permutation(arr)
        n_s = len(perm)
        n_fit = max(1, int(round(fit_frac * n_s)))
        n_cal = max(1, int(round(cal_frac * n_s)))
        fit_spks.update(perm[:n_fit].tolist())
        cal_spks.update(perm[n_fit : n_fit + n_cal].tolist())
        test_spks.update(perm[n_fit + n_cal :].tolist())

    assert fit_spks.isdisjoint(cal_spks)
    assert fit_spks.isdisjoint(test_spks)
    assert cal_spks.isdisjoint(test_spks)

    idx_fit, idx_cal, idx_test = [], [], []
    for i, r in enumerate(records):
        raw_spk = r["speaker_id"].split(":")[-1]
        if raw_spk in fit_spks:
            idx_fit.append(i)
        elif raw_spk in cal_spks:
            idx_cal.append(i)
        else:
            idx_test.append(i)

    # Verify utterance ID disjointness too
    id_fit = {records[i]["utt_id"] for i in idx_fit}
    id_cal = {records[i]["utt_id"] for i in idx_cal}
    id_test = {records[i]["utt_id"] for i in idx_test}
    assert id_fit.isdisjoint(id_cal) and id_fit.isdisjoint(id_test) and id_cal.isdisjoint(id_test)

    return np.array(idx_fit, dtype=int), np.array(idx_cal, dtype=int), np.array(idx_test, dtype=int)


def eval_rule_on_test(
    s_test: np.ndarray,
    D_test: np.ndarray,
    N_test: np.ndarray,
    H_test: np.ndarray,
    spk_test: List[str],
    lam: float,
    h_max: int,
    seed: int = 42,
    A_compare: np.ndarray | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if math.isinf(lam):
        A_test = np.zeros(len(s_test), dtype=np.float64)
    else:
        A_test = ((s_test >= lam) & (H_test <= h_max)).astype(np.float64)
    boot = speaker_clustered_bootstrap(
        D_test, N_test, A_test, spk_test, n_boot=1000, seed=seed, A_compare=A_compare
    )
    return A_test, boot


def evaluate_model(
    short_name: str,
    records: List[Dict[str, Any]],
    idx_fit: np.ndarray,
    idx_cal: np.ndarray,
    idx_test: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    X = np.array([r["features"] for r in records], dtype=np.float64)
    D = np.array([r["D"] for r in records], dtype=np.float64)
    N = np.array([r["N"] for r in records], dtype=np.float64)
    H = np.array([r["H"] for r in records], dtype=np.float64)
    avg_lp = np.array([r["avg_logprob"] for r in records], dtype=np.float64)
    neg_ent = -np.array([r["decoder_entropy"] for r in records], dtype=np.float64)
    spks = [r["speaker_id"].split(":")[-1] for r in records]

    X_fit, D_fit, N_fit, H_fit = X[idx_fit], D[idx_fit], N[idx_fit], H[idx_fit]
    X_cal, D_cal, N_cal, H_cal = X[idx_cal], D[idx_cal], N[idx_cal], H[idx_cal]
    X_test, D_test, N_test, H_test = X[idx_test], D[idx_test], N[idx_test], H[idx_test]
    spk_fit = [spks[i] for i in idx_fit]
    spk_cal = [spks[i] for i in idx_cal]
    spk_test = [spks[i] for i in idx_test]

    # Overall corpus statistics & Proposition 1 empirical covariance check
    W_all = D / np.maximum(N, 1.0)
    overall_cwer = float(np.sum(D) / np.sum(N))
    overall_uwer = float(np.mean(W_all))
    overall_uwer_clip = float(np.mean(np.minimum(W_all, 1.0)))
    cov_n_w = float(np.cov(N, W_all, ddof=0)[0, 1])
    halluc_gt_n = int(np.sum(D > N))
    halluc_gt_15h = int(np.sum(H > 1.5 * N))

    # ASM-002 bounds determined strictly on D_fit (zero peek at D_cal or D_test)
    N_max = max(90, int(math.ceil(1.20 * float(np.max(N_fit)))))
    cal_n_outliers = int(np.sum(N_cal > N_max))
    test_n_outliers = int(np.sum(N_test > N_max))

    H_max = min(N_max, int(math.ceil(float(np.percentile(H_fit, 98.5)))))
    max_utts_per_spk_fit = max(Counter(spk_fit).values())

    # Fit matched-feature predictors strictly on D_fit
    scorers = MatchedFeatureScorers(seed=seed).fit(X_fit, D_fit, N_fit)
    scores_by_name = {
        "rho_hat": (scorers.score_rho(X_fit), scorers.score_rho(X_cal), scorers.score_rho(X_test)),
        "u_hat": (scorers.score_u(X_fit), scorers.score_u(X_cal), scorers.score_u(X_test)),
        "avg_logprob": (avg_lp[idx_fit], avg_lp[idx_cal], avg_lp[idx_test]),
        "neg_entropy": (neg_ent[idx_fit], neg_ent[idx_cal], neg_ent[idx_test]),
    }

    s_fit_rho, s_cal_rho, s_test_rho = scores_by_name["rho_hat"]
    sweep_results = []
    ablation_results = []
    subgroup_alpha010 = {}

    for alpha in ALPHAS:
        lam_seq = build_dfit_fst_grid(
            s_fit_rho, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha, N_max=N_max, grid_size=40
        )
        # All calibration methods evaluated on identical rho_hat score (and Uncalibrated Accept-All)
        cal_outputs = [
            calibrate_sw_src_betting_fst(
                s_cal_rho, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, DELTA, n_perms=5, seed=seed
            ),
            calibrate_cluster_betting_fst(
                s_cal_rho, D_cal, N_cal, H_cal, spk_cal, lam_seq, H_max, N_max, max_utts_per_spk_fit, alpha, DELTA, n_perms=5, seed=seed
            ),
            calibrate_maurer_pontil(
                s_cal_rho, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, DELTA, mode="bonferroni"
            ),
            calibrate_maurer_pontil(
                s_cal_rho, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, DELTA, mode="fst"
            ),
            calibrate_hoeffding_fst(
                s_cal_rho, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, DELTA
            ),
            calibrate_studentized_fst(
                s_cal_rho, D_cal, N_cal, H_cal, lam_seq, H_max, alpha, DELTA
            ),
            calibrate_plugin_cwer(
                s_cal_rho, D_cal, N_cal, H_cal, lam_seq, H_max, alpha, use_gate=False
            ),
            calibrate_clipped_crc(
                s_cal_rho, D_cal, N_cal, lam_seq, alpha
            ),
            calibrate_utterance_scrc(
                s_cal_rho, D_cal, N_cal, lam_seq, alpha, DELTA, n_perms=5, seed=seed
            ),
            calibrate_nonmonotone_crc(
                s_cal_rho, D_cal, N_cal, lam_seq, alpha
            ),
            {"method": "Uncalibrated (Accept All)", "lambda_hat": -1e18, "H_max": 10**9},
        ]

        A_sw_test = None
        for co in cal_outputs:
            A_t, boot = eval_rule_on_test(
                s_test_rho, D_test, N_test, H_test, spk_test,
                co["lambda_hat"], co["H_max"], seed=seed + int(alpha * 1000)
            )
            if co["method"] == "SW-SRC (Betting-FST)":
                A_sw_test = A_t
            sweep_results.append({
                "model": short_name,
                "alpha": alpha,
                "method": co["method"],
                "lambda_hat": None if math.isinf(co["lambda_hat"]) else float(co["lambda_hat"]),
                "H_max": int(co["H_max"]),
                "test_cwer": boot["cwer"],
                "test_cwer_ci95": boot["cwer_ci95"],
                "test_uwer": boot["uwer"],
                "test_uwer_clip": boot["uwer_clip"],
                "test_word_coverage": boot["word_coverage"],
                "test_word_coverage_ci95": boot["word_coverage_ci95"],
                "test_utt_coverage": boot["utt_coverage"],
                "violates_alpha": bool(boot["cwer"] > alpha),
            })

        # Matched-feature scoring ablation under IDENTICAL SW-SRC (Betting-FST) calibrator!
        A_by_scorer = {}
        boot_by_scorer = {}
        for sc_name, (sf, sc, st) in scores_by_name.items():
            lseq_sc = build_dfit_fst_grid(
                sf, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha, N_max=N_max, grid_size=40
            )
            co_sc = calibrate_sw_src_betting_fst(
                sc, D_cal, N_cal, H_cal, lseq_sc, H_max, N_max, alpha, DELTA, n_perms=5, seed=seed
            )
            A_sc, b_sc = eval_rule_on_test(
                st, D_test, N_test, H_test, spk_test, co_sc["lambda_hat"], co_sc["H_max"], seed=seed + 77
            )
            A_by_scorer[sc_name] = A_sc
            boot_by_scorer[sc_name] = (co_sc, b_sc)

        # Paired speaker-clustered bootstrap comparing rho_hat against each alternative scorer
        for sc_name in ["rho_hat", "u_hat", "avg_logprob", "neg_entropy"]:
            co_sc, b_sc = boot_by_scorer[sc_name]
            paired = None
            if sc_name != "rho_hat":
                _, paired = eval_rule_on_test(
                    s_test_rho, D_test, N_test, H_test, spk_test,
                    boot_by_scorer["rho_hat"][0]["lambda_hat"], H_max,
                    seed=seed + 99, A_compare=A_by_scorer[sc_name]
                )
            ablation_results.append({
                "model": short_name,
                "alpha": alpha,
                "scorer": sc_name,
                "test_cwer": b_sc["cwer"],
                "test_cwer_ci95": b_sc["cwer_ci95"],
                "test_word_coverage": b_sc["word_coverage"],
                "test_word_coverage_ci95": b_sc["word_coverage_ci95"],
                "test_utt_coverage": b_sc["utt_coverage"],
                "violates_alpha": bool(b_sc["cwer"] > alpha),
                "delta_vs_rho_wcov": None if paired is None else paired["delta_word_coverage"],
                "delta_vs_rho_wcov_ci95": None if paired is None else paired["delta_word_coverage_ci95"],
                "delta_vs_rho_pval_gt0": None if paired is None else paired["delta_p_value_gt0"],
            })

        # Subgroup disparity breakdown at alpha = 0.10
        if abs(alpha - 0.10) < 1e-9 and A_sw_test is not None:
            test_recs = [records[i] for i in idx_test]
            q1, q2 = np.percentile(N_test, [33.33, 66.67])

            def _group_stats(mask: np.ndarray) -> Dict[str, float]:
                if np.sum(mask) == 0:
                    return {"n_utts": 0, "word_coverage": 0.0, "utt_coverage": 0.0, "cond_cwer": 0.0, "unfiltered_cwer": 0.0}
                m_all = compute_corpus_metrics(D_test[mask], N_test[mask], np.ones(int(np.sum(mask))))
                m_sw = compute_corpus_metrics(D_test[mask], N_test[mask], A_sw_test[mask])
                return {
                    "n_utts": int(np.sum(mask)),
                    "unfiltered_cwer": m_all["cwer"],
                    "cond_cwer": m_sw["cwer"],
                    "word_coverage": m_sw["word_coverage"],
                    "utt_coverage": m_sw["utt_coverage"],
                }

            snr_arr = np.array([r["snr_label"] for r in test_recs])
            sub_arr = np.array([r["subset"] for r in test_recs])
            subgroup_alpha010 = {
                "by_snr": {s: _group_stats(snr_arr == s) for s in SNR_LEVELS},
                "by_subset": {sub: _group_stats(sub_arr == sub) for sub in ["dev-clean", "dev-other", "test-clean", "test-other"]},
                "by_length_tertile": {
                    f"short (N<={int(q1)})": _group_stats(N_test <= q1),
                    f"medium ({int(q1)}<N<={int(q2)})": _group_stats((N_test > q1) & (N_test <= q2)),
                    f"long (N>{int(q2)})": _group_stats(N_test > q2),
                },
            }

    # Qualitative hallucination examples (D > N or H > 1.5*N) from test fold at alpha=0.10
    lam010_seq = build_dfit_fst_grid(s_fit_rho, D_fit, N_fit, H_fit, H_max=H_max, alpha=0.10, N_max=N_max, grid_size=40)
    sw010 = calibrate_sw_src_betting_fst(s_cal_rho, D_cal, N_cal, H_cal, lam010_seq, H_max, N_max, 0.10, DELTA, n_perms=5, seed=seed)
    lam010 = sw010["lambda_hat"]
    halluc_examples = []
    for pos, orig_i in enumerate(idx_test):
        r = records[orig_i]
        if r["D"] > r["N"]:
            acc_sw = (not math.isinf(lam010)) and (s_test_rho[pos] >= lam010) and (r["H"] <= H_max)
            rej_by_hgate = bool(r["H"] > H_max)
            halluc_examples.append({
                "model": short_name,
                "utt_id": r["utt_id"],
                "snr_label": r["snr_label"],
                "D": r["D"],
                "N": r["N"],
                "H": r["H"],
                "true_uwer": round(r["D"] / max(r["N"], 1), 3),
                "clipped_uwer": round(min(r["D"] / max(r["N"], 1), 1.0), 3),
                "accepted_by_swsrc_010": bool(acc_sw),
                "rejected_by_H_gate": rej_by_hgate,
                "ref_text": r["ref_text"][:140],
                "hyp_raw": r["hyp_raw"][:180],
            })
    halluc_examples.sort(key=lambda x: x["D"] - x["N"], reverse=True)

    return {
        "model": short_name,
        "corpus_summary": {
            "n_total": len(records),
            "n_fit": int(len(idx_fit)),
            "n_cal": int(len(idx_cal)),
            "n_test": int(len(idx_test)),
            "n_speakers_fit": len(set(spk_fit)),
            "n_speakers_cal": len(set(spk_cal)),
            "n_speakers_test": len(set(spk_test)),
            "overall_cwer": overall_cwer,
            "overall_uwer": overall_uwer,
            "overall_uwer_clip": overall_uwer_clip,
            "cov_N_W": cov_n_w,
            "cwer_minus_uwer": overall_cwer - overall_uwer,
            "hallucination_count_D_gt_N": halluc_gt_n,
            "hallucination_count_H_gt_1p5N": halluc_gt_15h,
            "N_max_used": int(N_max),
            "H_max_used": int(H_max),
            "max_N_fit": int(np.max(N_fit)),
            "max_N_cal": int(np.max(N_cal)),
            "max_N_test": int(np.max(N_test)),
            "cal_N_outliers_gt_Nmax": cal_n_outliers,
            "test_N_outliers_gt_Nmax": test_n_outliers,
        },
        "sweep_results": sweep_results,
        "ablation_results": ablation_results,
        "subgroup_alpha010": subgroup_alpha010,
        "top_hallucination_examples": halluc_examples[:8],
    }


def main() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()

    run_dir = ROOT / "experiments" / "runs" / "run_002_librispeech_multi_asr"
    plot_dir = run_dir / "plot_data"
    cache_dir = ROOT / ".autoresearch" / "scratch" / "asr_cache" / "librispeech"
    plot_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Check if ALL 4 model caches already exist (avoid reloading audio if cached)
    all_cached = all((cache_dir / f"{short}.json").exists() for short, _, _ in MODELS)
    if all_cached:
        samples, wavs = [], []
        print("[DATA] All 4 model caches found; loading cached decoded records directly.")
    else:
        samples, wavs = load_librispeech_balanced(per_subset=500, max_per_speaker=15, seed=42)

    all_model_reports = {}
    all_sweep_rows = []
    all_ablation_rows = []
    all_subgroup_rows = []
    all_halluc_rows = []

    idx_fit = idx_cal = idx_test = None
    for short_name, model_id, bs in MODELS:
        cpath = cache_dir / f"{short_name}.json"
        if cpath.exists():
            with open(cpath, "r") as f:
                records = json.load(f)
            print(f"[CACHE HIT] {short_name}: {len(records)} records")
        else:
            records = decode_dataset_with_model(
                model_id, samples, wavs, cache_path=cpath, batch_size=bs, max_new_tokens=224
            )

        if idx_fit is None:
            idx_fit, idx_cal, idx_test = speaker_grouped_3way_split(records, seed=42)
            print(f"[SPLIT] D_fit={len(idx_fit)}, D_cal={len(idx_cal)}, D_test={len(idx_test)} (strict speaker-disjoint)")

        rep = evaluate_model(short_name, records, idx_fit, idx_cal, idx_test, seed=42)
        all_model_reports[short_name] = rep
        all_sweep_rows.extend(rep["sweep_results"])
        all_ablation_rows.extend(rep["ablation_results"])
        all_halluc_rows.extend(rep["top_hallucination_examples"])

        for group_type, grp_dict in rep["subgroup_alpha010"].items():
            for grp_name, st in grp_dict.items():
                all_subgroup_rows.append({
                    "model": short_name,
                    "group_type": group_type,
                    "group_name": grp_name,
                    **st,
                })

        # Concise console summary at alpha=0.10
        print(f"\n=== {short_name} (overall cWER={rep['corpus_summary']['overall_cwer']:.4f}, uWER={rep['corpus_summary']['overall_uwer']:.4f}, D>N={rep['corpus_summary']['hallucination_count_D_gt_N']}) ===")
        for row in rep["sweep_results"]:
            if abs(row["alpha"] - 0.10) < 1e-9:
                print(
                    f"  {row['method']:38s} | cWER={row['test_cwer']:.4f} {row['test_cwer_ci95']} | "
                    f"wcov={row['test_word_coverage']:.4f} | viol={row['violates_alpha']}"
                )

    # Save decoupled CSVs for figures & tables
    with open(plot_dir / "calibration_sweep.csv", "w", newline="") as f:
        fields = [
            "model", "alpha", "method", "test_cwer", "cwer_ci_lo", "cwer_ci_hi",
            "test_uwer", "test_uwer_clip", "test_word_coverage", "wcov_ci_lo", "wcov_ci_hi",
            "test_utt_coverage", "violates_alpha",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_sweep_rows:
            w.writerow({
                "model": r["model"],
                "alpha": r["alpha"],
                "method": r["method"],
                "test_cwer": f"{r['test_cwer']:.6f}",
                "cwer_ci_lo": f"{r['test_cwer_ci95'][0]:.6f}",
                "cwer_ci_hi": f"{r['test_cwer_ci95'][1]:.6f}",
                "test_uwer": f"{r['test_uwer']:.6f}",
                "test_uwer_clip": f"{r['test_uwer_clip']:.6f}",
                "test_word_coverage": f"{r['test_word_coverage']:.6f}",
                "wcov_ci_lo": f"{r['test_word_coverage_ci95'][0]:.6f}",
                "wcov_ci_hi": f"{r['test_word_coverage_ci95'][1]:.6f}",
                "test_utt_coverage": f"{r['test_utt_coverage']:.6f}",
                "violates_alpha": r["violates_alpha"],
            })

    with open(plot_dir / "matched_feature_ablation.csv", "w", newline="") as f:
        fields = [
            "model", "alpha", "scorer", "test_cwer", "test_word_coverage",
            "wcov_ci_lo", "wcov_ci_hi", "delta_vs_rho_wcov", "delta_ci_lo", "delta_ci_hi", "delta_pval_gt0",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_ablation_rows:
            w.writerow({
                "model": r["model"],
                "alpha": r["alpha"],
                "scorer": r["scorer"],
                "test_cwer": f"{r['test_cwer']:.6f}",
                "test_word_coverage": f"{r['test_word_coverage']:.6f}",
                "wcov_ci_lo": f"{r['test_word_coverage_ci95'][0]:.6f}",
                "wcov_ci_hi": f"{r['test_word_coverage_ci95'][1]:.6f}",
                "delta_vs_rho_wcov": "" if r["delta_vs_rho_wcov"] is None else f"{r['delta_vs_rho_wcov']:.6f}",
                "delta_ci_lo": "" if r["delta_vs_rho_wcov_ci95"] is None else f"{r['delta_vs_rho_wcov_ci95'][0]:.6f}",
                "delta_ci_hi": "" if r["delta_vs_rho_wcov_ci95"] is None else f"{r['delta_vs_rho_wcov_ci95'][1]:.6f}",
                "delta_pval_gt0": "" if r["delta_vs_rho_pval_gt0"] is None else f"{r['delta_vs_rho_pval_gt0']:.6f}",
            })

    with open(plot_dir / "subgroup_disparity_snr_len.csv", "w", newline="") as f:
        fields = ["model", "group_type", "group_name", "n_utts", "unfiltered_cwer", "cond_cwer", "word_coverage", "utt_coverage"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_subgroup_rows:
            w.writerow({
                "model": r["model"],
                "group_type": r["group_type"],
                "group_name": r["group_name"],
                "n_utts": r["n_utts"],
                "unfiltered_cwer": f"{r['unfiltered_cwer']:.6f}",
                "cond_cwer": f"{r['cond_cwer']:.6f}",
                "word_coverage": f"{r['word_coverage']:.6f}",
                "utt_coverage": f"{r['utt_coverage']:.6f}",
            })

    with open(plot_dir / "hallucination_examples.csv", "w", newline="") as f:
        fields = [
            "model", "utt_id", "snr_label", "D", "N", "H", "true_uwer", "clipped_uwer",
            "accepted_by_swsrc_010", "rejected_by_H_gate", "ref_text", "hyp_raw",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_halluc_rows:
            w.writerow(r)

    elapsed = time.time() - t0
    metrics = {
        "run_id": "run_002_librispeech_multi_asr",
        "elapsed_seconds": round(elapsed, 2),
        "alphas": ALPHAS,
        "delta": DELTA,
        "snr_levels": SNR_LEVELS,
        "models": all_model_reports,
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nEXP-002 completed in {elapsed:.1f}s. Saved to {run_dir}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
