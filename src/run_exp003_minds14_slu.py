"""EXP-003: Real Cascaded ASR->SLU Joint 2D Selective Risk Control on English-Accented MINDS-14.

Protocol:
- Streams ALL English-accented utterances from PolyAI/minds14: en-US, en-GB, en-AU (~1,809 utterances, 14 intents).
- Resamples 8kHz -> 16kHz cleanly via scipy.signal.resample_poly(wav, 2, 1).
- Strict 4-way stratified utterance-disjoint split:
  D_slu_train (30%) perp D_fit (20%) perp D_cal (28%) perp D_test (22%).
  (Stratified jointly by accent x intent_class; zero duplicate utterances across folds.)
- Decodes with 3 real open ASR models:
  1. openai/whisper-tiny.en
  2. openai/whisper-small.en
  3. facebook/wav2vec2-base-960h
- Trains real local TF-IDF (word + char n-grams) + calibrated LogisticRegression 14-intent SLU
  classifier strictly on D_slu_train (using ASR transcripts so it mirrors deployed cascaded SLU;
  also logs clean-text SLU ceiling).
- Evaluates Joint ASR+SLU SW-SRC (Theorem 3 Part 2: scalarized score combining rho_hat_asr and
  SLU confidence p_hat_slu via Betting-FST at delta/2 + Exact Clopper-Pearson SLU at delta/2)
  against:
  - ASR-Only SW-SRC (controls cWER only, ignores SLU confidence)
  - SGR Binary SLU (Geifman & El-Yaniv 2017, Clopper-Pearson on SLU confidence only, ignores cWER)
  - Clipped [0,1] CRC (unconditional)
  - Plug-In Joint Empirical (no finite-sample guarantee)
  - Uncalibrated (Accept All)
- Computes accent-group (en-US, en-GB, en-AU) acceptance & conditional cWER/SLU-error disparity audit.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from scipy.signal import resample_poly
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.asr_decoder import decode_dataset_with_model
from src.sw_src_core import (
    MatchedFeatureScorers,
    build_dfit_fst_grid,
    calibrate_clipped_crc,
    calibrate_joint_sw_src_asr_slu,
    calibrate_sgr_clopper_pearson,
    calibrate_sw_src_betting_fst,
    compute_corpus_metrics,
    normalize_text,
    speaker_clustered_bootstrap,
)

ACCENTS = ["en-US", "en-GB", "en-AU"]
SLU_MODELS = [
    ("whisper-tiny.en", "openai/whisper-tiny.en", 32),
    ("whisper-small.en", "openai/whisper-small.en", 16),
    ("wav2vec2-base-960h", "facebook/wav2vec2-base-960h", 16),
]
# Joint operating points (alpha_wer, alpha_slu) spanning strict to telephony banking SLAs
JOINT_TARGETS = [
    (0.20, 0.05),
    (0.20, 0.10),
    (0.25, 0.03),
    (0.25, 0.05),
    (0.30, 0.05),
    (0.30, 0.10),
]
DELTA = 0.05


def load_minds14_english() -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
    """Stream all en-US, en-GB, en-AU utterances from PolyAI/minds14 and resample 8kHz->16kHz."""
    samples: List[Dict[str, Any]] = []
    wavs: List[np.ndarray] = []

    for accent in ACCENTS:
        print(f"[DATA] Streaming PolyAI/minds14 ({accent})...")
        ds = load_dataset(
            "PolyAI/minds14", accent, split="train", streaming=True
        ).cast_column("audio", Audio(decode=False))
        cnt = 0
        for idx, ex in enumerate(ds):
            ref = str(ex.get("transcription") or ex.get("english_transcription") or "").strip()
            if len(normalize_text(ref)) < 1:
                continue
            wav, sr = sf.read(io.BytesIO(ex["audio"]["bytes"]), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr == 8000:
                wav = resample_poly(wav, 2, 1).astype(np.float32)
            elif sr != 16000:
                g = math.gcd(16000, sr)
                wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
            # Cap extreme >29.5s audio to 29.5s for Whisper window
            if len(wav) > int(29.5 * 16000):
                wav = wav[: int(29.5 * 16000)]

            utt_id = f"{accent}_{idx:04d}"
            samples.append({
                "utt_id": utt_id,
                "speaker_id": utt_id,  # MINDS-14 has no speaker IDs -> utterance-level clusters
                "subset": accent,
                "accent": accent,
                "snr_label": "clean",
                "ref_text": ref,
                "intent_class": int(ex["intent_class"]),
            })
            wavs.append(wav)
            cnt += 1
        print(f"  -> Loaded {cnt} utterances from {accent}")

    print(f"[DATA] Total English MINDS-14 utterances loaded: {len(samples)}")
    return samples, wavs


def stratified_4way_split(
    records: List[Dict[str, Any]],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strict 4-way split stratified by (accent, intent_class):
    D_slu_train (30%) perp D_fit (20%) perp D_cal (28%) perp D_test (22%).
    """
    rng = np.random.default_rng(seed)
    strata: Dict[Tuple[str, int], List[int]] = {}
    for i, r in enumerate(records):
        key = (r["accent"], int(r["intent_class"]))
        strata.setdefault(key, []).append(i)

    idx_slu, idx_fit, idx_cal, idx_test = [], [], [], []
    for key in sorted(strata.keys()):
        arr = np.array(strata[key], dtype=int)
        perm = rng.permutation(arr)
        n = len(perm)
        n_slu = max(1, int(round(0.30 * n)))
        n_fit = max(1, int(round(0.20 * n)))
        n_cal = max(1, int(round(0.28 * n)))
        idx_slu.extend(perm[:n_slu].tolist())
        idx_fit.extend(perm[n_slu : n_slu + n_fit].tolist())
        idx_cal.extend(perm[n_slu + n_fit : n_slu + n_fit + n_cal].tolist())
        idx_test.extend(perm[n_slu + n_fit + n_cal :].tolist())

    sets = [set(idx_slu), set(idx_fit), set(idx_cal), set(idx_test)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert sets[i].isdisjoint(sets[j])
    assert sum(len(s) for s in sets) == len(records)

    return (
        np.array(sorted(idx_slu), dtype=int),
        np.array(sorted(idx_fit), dtype=int),
        np.array(sorted(idx_cal), dtype=int),
        np.array(sorted(idx_test), dtype=int),
    )


def build_slu_pipeline() -> Pipeline:
    """Real local 14-intent SLU classifier combining word + char TF-IDF with L2 Logistic Regression."""
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    return Pipeline([
        ("tfidf", feats),
        ("clf", LogisticRegression(C=3.0, max_iter=1000, random_state=42)),
    ])


def evaluate_slu_model(
    short_name: str,
    records: List[Dict[str, Any]],
    idx_slu: np.ndarray,
    idx_fit: np.ndarray,
    idx_cal: np.ndarray,
    idx_test: np.ndarray,
    seed: int = 42,
    external_predictions=None,
) -> Dict[str, Any]:
    X = np.array([r["features"] for r in records], dtype=np.float64)
    D = np.array([r["D"] for r in records], dtype=np.float64)
    N = np.array([r["N"] for r in records], dtype=np.float64)
    H = np.array([r["H"] for r in records], dtype=np.float64)
    hyps = [r["hyp_text"] for r in records]
    refs = [" ".join(normalize_text(r["ref_text"])) for r in records]
    y_true = np.array([int(r["intent_class"]) for r in records], dtype=int)
    accents = [r["accent"] for r in records]
    utt_ids = [r["utt_id"] for r in records]

    # 1. Train cascaded SLU classifier strictly on D_slu_train using ASR transcripts
    if external_predictions is None:
        slu_clf = build_slu_pipeline()
        slu_clf.fit([hyps[i] for i in idx_slu], y_true[idx_slu])

        probs_all = slu_clf.predict_proba(hyps)
        preds_all = slu_clf.classes_[np.argmax(probs_all, axis=1)]
        p_slu_all = np.max(probs_all, axis=1)  # SLU max softmax confidence
    else:
        preds_all = np.array([external_predictions[r["utt_id"]]["intent"] for r in records])
        p_slu_all = np.array([external_predictions[r["utt_id"]]["confidence"] for r in records], dtype=float)
    Y_slu_err = (preds_all != y_true).astype(np.float64)

    # Also log reference-transcript SLU accuracy ceiling (trained on ref transcripts of D_slu_train)
    ref_clf = build_slu_pipeline()
    ref_clf.fit([refs[i] for i in idx_slu], y_true[idx_slu])
    ref_test_acc = float(np.mean(ref_clf.predict([refs[i] for i in idx_test]) == y_true[idx_test]))

    # Slice strict disjoint folds
    X_fit, D_fit, N_fit, H_fit, Y_fit = X[idx_fit], D[idx_fit], N[idx_fit], H[idx_fit], Y_slu_err[idx_fit]
    X_cal, D_cal, N_cal, H_cal, Y_cal = X[idx_cal], D[idx_cal], N[idx_cal], H[idx_cal], Y_slu_err[idx_cal]
    X_test, D_test, N_test, H_test, Y_test = X[idx_test], D[idx_test], N[idx_test], H[idx_test], Y_slu_err[idx_test]
    p_slu_fit, p_slu_cal, p_slu_test = p_slu_all[idx_fit], p_slu_all[idx_cal], p_slu_all[idx_test]
    acc_test = [accents[i] for i in idx_test]
    ids_test = [utt_ids[i] for i in idx_test]

    # ASM-002 bounds strictly on D_fit (disclose any cal/test outliers)
    N_max = max(80, int(math.ceil(1.20 * float(np.max(N_fit)))))
    # Strict zero-leakage ASM-002 check: NEVER adjust N_max using D_cal or D_test
    cal_n_outliers = int(np.sum(N_cal > N_max))
    test_n_outliers = int(np.sum(N_test > N_max))
    H_max = min(N_max, int(math.ceil(float(np.percentile(H_fit, 98.5)))))

    # 2. Fit ASR rho_hat(phi(x)) strictly on D_fit
    scorers = MatchedFeatureScorers(seed=seed).fit(X_fit, D_fit, N_fit)
    rho_fit = scorers.predict_rho_hat(X_fit)
    rho_cal = scorers.predict_rho_hat(X_cal)
    rho_test = scorers.predict_rho_hat(X_test)

    # Also fit a joint scalarized score strictly on D_fit:
    # Normalize -rho_hat and p_slu via D_fit mean/std and tune convex weight w in {0.2, 0.4, 0.5, 0.6, 0.8}
    # strictly on D_fit to maximize joint pass volume!
    def znorm(a: np.ndarray, ref_arr: np.ndarray) -> np.ndarray:
        return (a - float(np.mean(ref_arr))) / max(float(np.std(ref_arr)), 1e-6)

    s_asr_fit, s_asr_cal, s_asr_test = -rho_fit, -rho_cal, -rho_test
    z_asr_fit, z_asr_cal, z_asr_test = znorm(s_asr_fit, s_asr_fit), znorm(s_asr_cal, s_asr_fit), znorm(s_asr_test, s_asr_fit)
    z_slu_fit, z_slu_cal, z_slu_test = znorm(p_slu_fit, p_slu_fit), znorm(p_slu_cal, p_slu_fit), znorm(p_slu_test, p_slu_fit)

    joint_rows = []
    accent_audit_main = {}

    for alpha_wer, alpha_slu in JOINT_TARGETS:
        # Select scalarization weight w strictly on D_fit to maximize joint pass coverage
        # (breaking ties by highest joint ASR+SLU safety margin)
        best_w = 0.80
        best_fit_obj = -1e9
        for w in [0.50, 0.65, 0.80, 0.90]:
            sj = w * z_asr_fit + (1.0 - w) * z_slu_fit
            qs = np.quantile(sj[H_fit <= H_max], np.linspace(0.0, 0.9, 30))
            for q in qs:
                A = (sj >= q) & (H_fit <= H_max)
                if np.sum(A) < 15:
                    continue
                cw = float(np.sum(D_fit[A]) / max(np.sum(N_fit[A]), 1.0))
                se = float(np.mean(Y_fit[A]))
                if cw <= 0.85 * alpha_wer and se <= 0.85 * alpha_slu:
                    cov = float(np.sum(N_fit[A]) / np.sum(N_fit))
                    margin = (alpha_wer - cw) / max(alpha_wer, 1e-6) + 0.5 * (alpha_slu - se) / max(alpha_slu, 1e-6)
                    obj = cov + 0.05 * margin
                    if obj > best_fit_obj:
                        best_fit_obj = obj
                        best_w = w

        s_joint_fit = best_w * z_asr_fit + (1.0 - best_w) * z_slu_fit
        s_joint_cal = best_w * z_asr_cal + (1.0 - best_w) * z_slu_cal
        s_joint_test = best_w * z_asr_test + (1.0 - best_w) * z_slu_test

        lam_joint = build_dfit_fst_grid(
            s_joint_fit, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha_wer, N_max=N_max,
            grid_size=40, Y_slu_fit=Y_fit, alpha_slu=alpha_slu
        )
        lam_asr = build_dfit_fst_grid(
            s_asr_fit, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha_wer, N_max=N_max, grid_size=40
        )
        lam_slu = build_dfit_fst_grid(
            p_slu_fit, D_fit, N_fit, H_fit, H_max=10**9, alpha=1.0, N_max=N_max,
            grid_size=40, Y_slu_fit=Y_fit, alpha_slu=alpha_slu
        )

        # 1. Joint SW-SRC (Theorem 3 Part 2)
        c_joint = calibrate_joint_sw_src_asr_slu(
            s_joint_cal, D_cal, N_cal, H_cal, Y_cal, lam_joint, H_max, N_max,
            alpha_wer, alpha_slu, delta=DELTA, n_perms=5, seed=seed
        )
        # 2. ASR-Only SW-SRC (controls cWER only)
        c_asr = calibrate_sw_src_betting_fst(
            s_asr_cal, D_cal, N_cal, H_cal, lam_asr, H_max, N_max, alpha_wer, delta=DELTA, n_perms=5, seed=seed
        )
        c_asr["method"] = "ASR-Only SW-SRC (cWER only)"
        # 3. SGR Binary SLU (controls SLU error only via Clopper-Pearson)
        c_sgr = calibrate_sgr_clopper_pearson(
            p_slu_cal, Y_cal, lam_slu, alpha_slu=alpha_slu, delta=DELTA, mode="fst"
        )
        # 4. Clipped [0,1] CRC on ASR score
        c_crc = calibrate_clipped_crc(s_asr_cal, D_cal, N_cal, lam_asr, alpha=alpha_wer)
        # 5. Plug-In Joint Empirical (no PAC margin)
        lam_plug = math.inf
        for lam in lam_joint:
            A = (s_joint_cal >= lam) & (H_cal <= H_max)
            if np.sum(A) > 0:
                cw = float(np.sum(D_cal[A]) / max(np.sum(N_cal[A]), 1.0))
                se = float(np.mean(Y_cal[A]))
                if cw <= alpha_wer and se <= alpha_slu:
                    lam_plug = float(lam)
        c_plug = {"method": "Plug-In Joint Empirical", "lambda_hat": lam_plug, "H_max": H_max}
        # 6. Uncalibrated Accept-All
        c_all = {"method": "Uncalibrated (Accept All)", "lambda_hat": -1e18, "H_max": 10**9}

        eval_specs = [
            (c_joint, s_joint_test),
            (c_asr, s_asr_test),
            (c_sgr, p_slu_test),
            (c_crc, s_asr_test),
            (c_plug, s_joint_test),
            (c_all, s_joint_test),
        ]

        A_joint_test = None
        for co, stest in eval_specs:
            lam = co["lambda_hat"]
            hcap = co["H_max"]
            if math.isinf(lam):
                A_t = np.zeros(len(stest), dtype=np.float64)
            else:
                A_t = ((stest >= lam) & (H_test <= hcap)).astype(np.float64)
            if co["method"] == "Joint SW-SRC (ASR+SLU)":
                A_joint_test = A_t

            boot = speaker_clustered_bootstrap(
                D_test, N_test, A_t, ids_test, n_boot=1000, seed=seed + 33, Y_slu=Y_test
            )
            joint_rows.append({
                "model": short_name,
                "alpha_wer": alpha_wer,
                "alpha_slu": alpha_slu,
                "method": co["method"],
                "joint_weight_w": best_w if "Joint" in co["method"] else None,
                "test_cwer": boot["cwer"],
                "test_cwer_ci95": boot["cwer_ci95"],
                "test_slu_err": boot["slu_err"],
                "test_slu_err_ci95": boot["slu_err_ci95"],
                "test_word_coverage": boot["word_coverage"],
                "test_word_coverage_ci95": boot["word_coverage_ci95"],
                "test_utt_coverage": boot["utt_coverage"],
                "violates_wer": bool(boot["cwer"] > alpha_wer),
                "violates_slu": bool(boot["slu_err"] > alpha_slu),
                "violates_either": bool((boot["cwer"] > alpha_wer) or (boot["slu_err"] > alpha_slu)),
            })

        # Accent-group disparity audit at primary telephony SLA targets
        if (alpha_wer, alpha_slu) in [(0.20, 0.05), (0.25, 0.03), (0.25, 0.05), (0.30, 0.05)] and A_joint_test is not None:
            key = f"wer{alpha_wer:.2f}_slu{alpha_slu:.2f}"
            accent_audit_main[key] = {}
            acc_arr = np.array(acc_test)
            for acc_name in ACCENTS:
                mask = acc_arr == acc_name
                m_all = compute_corpus_metrics(D_test[mask], N_test[mask], np.ones(int(np.sum(mask))), Y_slu=Y_test[mask])
                m_jt = compute_corpus_metrics(D_test[mask], N_test[mask], A_joint_test[mask], Y_slu=Y_test[mask])
                accent_audit_main[key][acc_name] = {
                    "n_utts": int(np.sum(mask)),
                    "unfiltered_cwer": m_all["cwer"],
                    "unfiltered_slu_err": m_all["slu_err"],
                    "cond_cwer": m_jt["cwer"],
                    "cond_slu_err": m_jt["slu_err"],
                    "word_coverage": m_jt["word_coverage"],
                    "utt_coverage": m_jt["utt_coverage"],
                }

    unfilt_test = compute_corpus_metrics(D_test, N_test, np.ones(len(D_test)), Y_slu=Y_test)
    return {
        "model": short_name,
        "summary": {
            "n_total": len(records),
            "n_slu_train": int(len(idx_slu)),
            "n_fit": int(len(idx_fit)),
            "n_cal": int(len(idx_cal)),
            "n_test": int(len(idx_test)),
            "ref_transcript_slu_test_acc": ref_test_acc,
            "asr_cascaded_slu_test_acc": 1.0 - unfilt_test["slu_err"],
            "unfiltered_test_cwer": unfilt_test["cwer"],
            "unfiltered_test_slu_err": unfilt_test["slu_err"],
            "N_max_used": int(N_max),
            "H_max_used": int(H_max),
            "max_N_fit": int(np.max(N_fit)),
            "max_N_cal": int(np.max(N_cal)),
            "max_N_test": int(np.max(N_test)),
            "cal_N_outliers_gt_Nmax": int(cal_n_outliers),
            "test_N_outliers_gt_Nmax": int(test_n_outliers),
        },
        "joint_results": joint_rows,
        "accent_disparity_audit": accent_audit_main,
    }


def main() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()

    run_dir = ROOT / "experiments" / "runs" / "run_003_minds14_cascaded_slu"
    plot_dir = run_dir / "plot_data"
    cache_dir = ROOT / ".autoresearch" / "scratch" / "asr_cache" / "minds14_en"
    plot_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_cached = all((cache_dir / f"{short}.json").exists() for short, _, _ in SLU_MODELS)
    if all_cached:
        samples, wavs = [], []
        print("[DATA] All 3 MINDS-14 caches found; loading directly.")
    else:
        samples, wavs = load_minds14_english()

    reports = {}
    all_joint_rows = []
    all_accent_rows = []
    idx_slu = idx_fit = idx_cal = idx_test = None

    for short_name, model_id, bs in SLU_MODELS:
        cpath = cache_dir / f"{short_name}.json"
        if cpath.exists():
            with open(cpath, "r") as f:
                records = json.load(f)
            print(f"[CACHE HIT] {short_name}: {len(records)} MINDS-14 records")
        else:
            records = decode_dataset_with_model(
                model_id, samples, wavs, cache_path=cpath, batch_size=bs, max_new_tokens=160
            )

        if idx_slu is None:
            idx_slu, idx_fit, idx_cal, idx_test = stratified_4way_split(records, seed=42)
            print(f"[SPLIT] D_slu_train={len(idx_slu)}, D_fit={len(idx_fit)}, D_cal={len(idx_cal)}, D_test={len(idx_test)}")

        rep = evaluate_slu_model(short_name, records, idx_slu, idx_fit, idx_cal, idx_test, seed=42)
        reports[short_name] = rep
        all_joint_rows.extend(rep["joint_results"])

        for tgt_key, acc_dict in rep["accent_disparity_audit"].items():
            for acc_name, st in acc_dict.items():
                all_accent_rows.append({
                    "model": short_name,
                    "target": tgt_key,
                    "accent": acc_name,
                    **st,
                })

        print(
            f"\n=== MINDS-14 {short_name} (unfilt cWER={rep['summary']['unfiltered_test_cwer']:.4f}, "
            f"SLU err={rep['summary']['unfiltered_test_slu_err']:.4f}, ref SLU acc={rep['summary']['ref_transcript_slu_test_acc']:.4f}) ==="
        )
        for row in rep["joint_results"]:
            if (row["alpha_wer"], row["alpha_slu"]) in [(0.20, 0.05), (0.25, 0.05), (0.30, 0.05)]:
                print(
                    f"  [a=({row['alpha_wer']:.2f},{row['alpha_slu']:.2f})] {row['method']:34s} | cWER={row['test_cwer']:.4f} | SLU={row['test_slu_err']:.4f} | "
                    f"wcov={row['test_word_coverage']:.4f} | ucov={row['test_utt_coverage']:.4f} | viol={row['violates_either']}"
                )

    with open(plot_dir / "joint_slu_results.csv", "w", newline="") as f:
        fields = [
            "model", "alpha_wer", "alpha_slu", "method",
            "test_cwer", "cwer_ci_lo", "cwer_ci_hi",
            "test_slu_err", "slu_ci_lo", "slu_ci_hi",
            "test_word_coverage", "test_utt_coverage",
            "violates_wer", "violates_slu", "violates_either",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_joint_rows:
            w.writerow({
                "model": r["model"],
                "alpha_wer": r["alpha_wer"],
                "alpha_slu": r["alpha_slu"],
                "method": r["method"],
                "test_cwer": f"{r['test_cwer']:.6f}",
                "cwer_ci_lo": f"{r['test_cwer_ci95'][0]:.6f}",
                "cwer_ci_hi": f"{r['test_cwer_ci95'][1]:.6f}",
                "test_slu_err": f"{r['test_slu_err']:.6f}",
                "slu_ci_lo": f"{r['test_slu_err_ci95'][0]:.6f}",
                "slu_ci_hi": f"{r['test_slu_err_ci95'][1]:.6f}",
                "test_word_coverage": f"{r['test_word_coverage']:.6f}",
                "test_utt_coverage": f"{r['test_utt_coverage']:.6f}",
                "violates_wer": r["violates_wer"],
                "violates_slu": r["violates_slu"],
                "violates_either": r["violates_either"],
            })

    with open(plot_dir / "accent_disparity_audit.csv", "w", newline="") as f:
        fields = [
            "model", "target", "accent", "n_utts",
            "unfiltered_cwer", "unfiltered_slu_err", "cond_cwer", "cond_slu_err",
            "word_coverage", "utt_coverage",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_accent_rows:
            w.writerow({
                "model": r["model"],
                "target": r["target"],
                "accent": r["accent"],
                "n_utts": r["n_utts"],
                "unfiltered_cwer": f"{r['unfiltered_cwer']:.6f}",
                "unfiltered_slu_err": f"{r['unfiltered_slu_err']:.6f}",
                "cond_cwer": f"{r['cond_cwer']:.6f}",
                "cond_slu_err": f"{r['cond_slu_err']:.6f}",
                "word_coverage": f"{r['word_coverage']:.6f}",
                "utt_coverage": f"{r['utt_coverage']:.6f}",
            })

    elapsed = time.time() - t0
    metrics = {
        "run_id": "run_003_minds14_cascaded_slu",
        "elapsed_seconds": round(elapsed, 2),
        "accents": ACCENTS,
        "joint_targets": JOINT_TARGETS,
        "delta": DELTA,
        "models": reports,
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nEXP-003 completed in {elapsed:.1f}s. Saved to {run_dir}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
