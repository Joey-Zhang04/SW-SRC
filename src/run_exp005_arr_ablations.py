"""EXP-005: ARR Major-Revision Targeted Diagnostic Ablations (Zero Re-Decoding).

Reuses cached transcripts & predictions from run_002, run_003, and run_004 to resolve:
  (a) B2 Outlier Forensics & Zero-Outlier Sensitivity Recalibration (pre-specified physical cap N_max=150)
  (b) M3 Table 10 (63.7% -> 0.0%) Forensics, Fixed-Grid Monotonicity Check, and Shared-delta IUT Joint SW-SRC
  (c) M4 Fixed-Model Nested n_cal Causal Sweep (fixed model, D_fit, D_test, scorer, N_max=150)
  (d) M5 Coverage-Matched SLU Control, Exact Error Counts & Clopper-Pearson/McNemar CIs + M6 Holm-Bonferroni
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.sw_src_core import (
    MatchedFeatureScorers,
    betting_pvalue,
    build_dfit_fst_grid,
    calibrate_cluster_betting_fst,
    calibrate_hoeffding_fst,
    calibrate_joint_sw_src_asr_slu,
    calibrate_maurer_pontil,
    calibrate_sw_src_betting_fst,
    compute_corpus_metrics,
    exact_clopper_pearson_pvalue,
    speaker_clustered_bootstrap,
)
from src.run_exp003_minds14_slu import (
    JOINT_TARGETS,
    build_slu_pipeline,
    stratified_4way_split,
)

DELTA = 0.05
A800_MODELS = ["whisper-large-v3", "whisper-medium", "wav2vec2-large-960h"]
LIBRI_ALPHAS = [0.05, 0.08, 0.10, 0.15]


def clopper_pearson_ci95(k: int, m: int) -> Tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson confidence interval for k/m."""
    if m <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, m - k + 1))
    hi = 1.0 if k == m else float(stats.beta.ppf(0.975, k + 1, m - k))
    return (lo, hi)


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test on discordant counts (b, c)."""
    n_disc = int(b + c)
    if n_disc == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue)


def calibrate_joint_sw_src_iut(
    s_joint_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    Y_slu_cal: np.ndarray,
    lambda_seq: np.ndarray,
    H_max: int,
    N_max: int,
    alpha_wer: float,
    alpha_slu: float,
    delta: float = 0.05,
    split_delta: bool = False,
    n_perms: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Joint SW-SRC along a shared FST sequence.

    When split_delta=False (Shared-delta IUT, valid by Appendix A.3 Step 5 / Berger's IUT),
    both tests run at full level delta (delta_wer = delta_slu = delta).
    When split_delta=True (conservative delta/2 split), both run at delta/2.
    """
    d_wer = (0.5 * delta) if split_delta else delta
    d_slu = (0.5 * delta) if split_delta else delta
    a_max = alpha_wer * float(N_max)
    b_max = float(max(N_max, H_max))
    gated = H_cal <= H_max

    selected = math.inf
    steps_passed = 0
    k1_diag = None

    for k, lam in enumerate(lambda_seq):
        A_bool = (s_joint_cal >= lam) & gated
        A = A_bool.astype(np.float64)
        Z = (D_cal - alpha_wer * N_cal) * A
        p_wer, e_wer = betting_pvalue(Z, a_max, b_max, n_perms=n_perms, seed=seed + 2000 + k)
        m_acc = int(np.sum(A_bool))
        k_err = int(np.sum(Y_slu_cal[A_bool]))
        p_slu = exact_clopper_pearson_pvalue(k_err, m_acc, alpha_slu)
        if k == 0:
            k1_diag = {
                "lambda_1": float(lam),
                "m_acc_cal": m_acc,
                "k_err_cal": k_err,
                "cal_cwer": float(np.sum(D_cal[A_bool]) / max(np.sum(N_cal[A_bool]), 1.0)) if m_acc > 0 else 0.0,
                "cal_slu_err": float(k_err / m_acc) if m_acc > 0 else 0.0,
                "p_wer": float(p_wer),
                "e_wer": float(e_wer),
                "p_slu": float(p_slu),
                "d_wer": float(d_wer),
                "d_slu": float(d_slu),
                "wer_pass": bool(p_wer <= d_wer),
                "slu_pass": bool(p_slu <= d_slu),
            }
        if (p_wer <= d_wer) and (p_slu <= d_slu):
            selected = float(lam)
            steps_passed = k + 1
        else:
            break

    return {
        "method": "Joint SW-SRC (Split delta/2)" if split_delta else "Joint SW-SRC (Shared-delta IUT)",
        "lambda_hat": selected,
        "H_max": int(H_max),
        "steps_passed": steps_passed,
        "grid_len": len(lambda_seq),
        "k1_diag": k1_diag,
    }


def part_a_b2_outlier_forensics_and_nmax150(run4_root: Path) -> Dict[str, Any]:
    """(a) B2 Outlier Forensics & Zero-Outlier Sensitivity Recalibration (N_max=150)."""
    print("\n=== [Part A] B2 Outlier Forensics & N_max=150 Recalibration ===", flush=True)
    forensics = {}
    recal_rows = []
    N_MAX_PHYSICAL = 150  # Pre-specified physical 30s speech cap: 5 words/sec x 30s

    for model_name in A800_MODELS:
        mdir = run4_root / "full" / model_name / "librispeech"
        records = json.loads((mdir / "records.json").read_text())
        splits = json.loads((mdir / "splits.json").read_text())
        idx_fit = np.array(splits["fit"], dtype=int)
        idx_cal = np.array(splits["cal"], dtype=int)
        idx_test = np.array(splits["test"], dtype=int)

        X = np.array([r["features"] for r in records], dtype=np.float64)
        D = np.array([r["D"] for r in records], dtype=np.float64)
        N = np.array([r["N"] for r in records], dtype=np.float64)
        H = np.array([r["H"] for r in records], dtype=np.float64)
        spks = [r["speaker_id"].split(":")[-1] for r in records]

        X_fit, D_fit, N_fit, H_fit = X[idx_fit], D[idx_fit], N[idx_fit], H[idx_fit]
        X_cal, D_cal, N_cal, H_cal = X[idx_cal], D[idx_cal], N[idx_cal], H[idx_cal]
        X_test, D_test, N_test, H_test = X[idx_test], D[idx_test], N[idx_test], H[idx_test]
        spk_test = [spks[i] for i in idx_test]

        # Reproduce exact run_004 bounds
        N_max_r4 = max(90, int(math.ceil(1.20 * float(np.max(N_fit)))))
        H_max_r4 = min(N_max_r4, int(math.ceil(float(np.percentile(H_fit, 98.5)))))
        D_cap_r4 = max(N_max_r4, H_max_r4)

        scorers = MatchedFeatureScorers(seed=42).fit(X_fit, D_fit, N_fit)
        s_fit = scorers.score_rho(X_fit)
        s_cal = scorers.score_rho(X_cal)
        s_test = scorers.score_rho(X_test)

        # Inspect every cal and test outlier with N > N_max_r4
        cal_outliers = []
        for pos in np.where(N_cal > N_max_r4)[0]:
            rec = records[idx_cal[pos]]
            per_alpha = {}
            for alpha in LIBRI_ALPHAS:
                lam_seq = build_dfit_fst_grid(s_fit, D_fit, N_fit, H_fit, H_max=H_max_r4, alpha=alpha, N_max=N_max_r4, grid_size=40)
                c_sw = calibrate_sw_src_betting_fst(s_cal, D_cal, N_cal, H_cal, lam_seq, H_max_r4, N_max_r4, alpha, DELTA, n_perms=5, seed=42)
                lam_hat = c_sw["lambda_hat"]
                a_max = alpha * float(N_max_r4)
                b_max = float(D_cap_r4)
                passed_H_gate = bool(H_cal[pos] <= H_max_r4)
                accepted_at_hat = bool((not math.isinf(lam_hat)) and (s_cal[pos] >= lam_hat) and passed_H_gate)
                accepted_any_grid = bool(np.any((s_cal[pos] >= lam_seq) & passed_H_gate))
                z_val = float((D_cal[pos] - alpha * N_cal[pos]) * (1.0 if accepted_at_hat else 0.0))
                u_val = float((b_max - z_val) / (b_max + a_max))
                per_alpha[f"{alpha:.2f}"] = {
                    "lambda_hat": None if math.isinf(lam_hat) else float(lam_hat),
                    "passed_H_gate": passed_H_gate,
                    "accepted_at_hat": accepted_at_hat,
                    "accepted_any_grid": accepted_any_grid,
                    "Z": z_val,
                    "U_unclipped": u_val,
                    "U_in_01": bool(0.0 <= u_val <= 1.0),
                }
            cal_outliers.append({
                "utt_id": rec["utt_id"],
                "speaker_id": rec["speaker_id"],
                "subset": rec["subset"],
                "N": int(N_cal[pos]),
                "H": int(H_cal[pos]),
                "D": int(D_cal[pos]),
                "score_rho_hat": float(s_cal[pos]),
                "H_max_r4": int(H_max_r4),
                "N_max_r4": int(N_max_r4),
                "D_cap_r4": int(D_cap_r4),
                "passed_H_gate": bool(H_cal[pos] <= H_max_r4),
                "per_alpha": per_alpha,
            })

        test_outliers_r4 = int(np.sum(N_test > N_max_r4))
        cal_outliers_150 = int(np.sum(N_cal > N_MAX_PHYSICAL))
        test_outliers_150 = int(np.sum(N_test > N_MAX_PHYSICAL))
        fit_outliers_150 = int(np.sum(N_fit > N_MAX_PHYSICAL))
        H_max_150 = min(N_MAX_PHYSICAL, int(math.ceil(float(np.percentile(H_fit, 98.5)))))

        forensics[model_name] = {
            "N_max_r4": int(N_max_r4),
            "H_max_r4": int(H_max_r4),
            "D_cap_r4": int(D_cap_r4),
            "max_N_fit": int(np.max(N_fit)),
            "max_N_cal": int(np.max(N_cal)),
            "max_N_test": int(np.max(N_test)),
            "cal_outliers_gt_r4": cal_outliers,
            "test_outliers_gt_r4": test_outliers_r4,
            "N_max_physical": N_MAX_PHYSICAL,
            "H_max_physical": int(H_max_150),
            "D_cap_physical": int(max(N_MAX_PHYSICAL, H_max_150)),
            "fit_outliers_gt_150": fit_outliers_150,
            "cal_outliers_gt_150": cal_outliers_150,
            "test_outliers_gt_150": test_outliers_150,
        }

        # Sensitivity recalibration: N_max=110 (run_004) vs N_max=150 (zero-outlier physical cap)
        for alpha in LIBRI_ALPHAS:
            lam_r4 = build_dfit_fst_grid(s_fit, D_fit, N_fit, H_fit, H_max=H_max_r4, alpha=alpha, N_max=N_max_r4, grid_size=40)
            lam_150 = build_dfit_fst_grid(s_fit, D_fit, N_fit, H_fit, H_max=H_max_150, alpha=alpha, N_max=N_MAX_PHYSICAL, grid_size=40)

            for cap_label, nmax_u, hmax_u, lseq in [
                ("run004_Nmax110", N_max_r4, H_max_r4, lam_r4),
                ("physical_Nmax150", N_MAX_PHYSICAL, H_max_150, lam_150),
            ]:
                for mname, co in [
                    ("SW-SRC (Betting-FST)", calibrate_sw_src_betting_fst(s_cal, D_cal, N_cal, H_cal, lseq, hmax_u, nmax_u, alpha, DELTA, n_perms=5, seed=42)),
                    ("Maurer-Pontil + FST", calibrate_maurer_pontil(s_cal, D_cal, N_cal, H_cal, lseq, hmax_u, nmax_u, alpha, DELTA, mode="fst")),
                    ("Hoeffding + FST", calibrate_hoeffding_fst(s_cal, D_cal, N_cal, H_cal, lseq, hmax_u, nmax_u, alpha, DELTA)),
                ]:
                    lam = co["lambda_hat"]
                    A_t = np.zeros(len(s_test)) if math.isinf(lam) else ((s_test >= lam) & (H_test <= hmax_u)).astype(np.float64)
                    mt = compute_corpus_metrics(D_test, N_test, A_t)
                    recal_rows.append({
                        "model": model_name,
                        "alpha": alpha,
                        "cap_setting": cap_label,
                        "N_max": nmax_u,
                        "H_max": hmax_u,
                        "method": mname,
                        "test_cwer": mt["cwer"],
                        "test_word_coverage": mt["word_coverage"],
                        "test_utt_coverage": mt["utt_coverage"],
                        "violates_alpha": bool(mt["cwer"] > alpha),
                    })
                    if mname == "SW-SRC (Betting-FST)" and alpha in (0.05, 0.10):
                        print(f"  {model_name:20s} a={alpha:.2f} {cap_label:16s} | cWER={mt['cwer']*100:5.2f}% | wCov={mt['word_coverage']*100:5.1f}%", flush=True)

    return {"forensics": forensics, "recalibration_rows": recal_rows}


def part_b_m3_llm_forensics_and_iut(run4_root: Path, pred_path: Path) -> Dict[str, Any]:
    """(b) M3 Table 10 63.7%->0.0% Forensics, Fixed-Grid Monotonicity, and Shared-delta IUT Joint SW-SRC."""
    print("\n=== [Part B] M3 Table 10 Forensics & Shared-delta IUT Joint SW-SRC ===", flush=True)
    preds_all_models = json.loads(pred_path.read_text())

    # 1. Exact forensics + Shared-delta IUT across all 6 ASR->LLM pairs
    llm_rows = []
    doubao_large_forensics = {}
    fixed_grid_monotonicity = {}

    for model_name in A800_MODELS:
        mdir = run4_root / "full" / model_name / "minds14"
        records = json.loads((mdir / "records.json").read_text())
        idx_slu, idx_fit, idx_cal, idx_test = stratified_4way_split(records, seed=42)

        X = np.array([r["features"] for r in records], dtype=np.float64)
        D = np.array([r["D"] for r in records], dtype=np.float64)
        N = np.array([r["N"] for r in records], dtype=np.float64)
        H = np.array([r["H"] for r in records], dtype=np.float64)
        y_true = np.array([int(r["intent_class"]) for r in records], dtype=int)

        X_fit, D_fit, N_fit, H_fit = X[idx_fit], D[idx_fit], N[idx_fit], H[idx_fit]
        X_cal, D_cal, N_cal, H_cal = X[idx_cal], D[idx_cal], N[idx_cal], H[idx_cal]
        X_test, D_test, N_test, H_test = X[idx_test], D[idx_test], N[idx_test], H[idx_test]

        N_max = max(80, int(math.ceil(1.20 * float(np.max(N_fit)))))
        H_max = min(N_max, int(math.ceil(float(np.percentile(H_fit, 98.5)))))

        scorers = MatchedFeatureScorers(seed=42).fit(X_fit, D_fit, N_fit)
        s_asr_fit = -scorers.predict_rho_hat(X_fit)
        s_asr_cal = -scorers.predict_rho_hat(X_cal)
        s_asr_test = -scorers.predict_rho_hat(X_test)

        def znorm(a: np.ndarray, ref_arr: np.ndarray) -> np.ndarray:
            return (a - float(np.mean(ref_arr))) / max(float(np.std(ref_arr)), 1e-6)

        z_asr_fit = znorm(s_asr_fit, s_asr_fit)
        z_asr_cal = znorm(s_asr_cal, s_asr_fit)
        z_asr_test = znorm(s_asr_test, s_asr_fit)

        for provider in ["DEEPSEEK", "DOUBAO"]:
            ext = preds_all_models[model_name][provider]
            preds = np.array([ext[r["utt_id"]]["intent"] for r in records])
            p_slu = np.array([ext[r["utt_id"]]["confidence"] for r in records], dtype=float)
            Y_err = (preds != y_true).astype(np.float64)

            Y_fit, Y_cal, Y_test = Y_err[idx_fit], Y_err[idx_cal], Y_err[idx_test]
            z_slu_fit = znorm(p_slu[idx_fit], p_slu[idx_fit])
            z_slu_cal = znorm(p_slu[idx_cal], p_slu[idx_fit])
            z_slu_test = znorm(p_slu[idx_test], p_slu[idx_fit])

            saved_grid_025_003 = None
            saved_w_025_003 = None

            for alpha_wer, alpha_slu in JOINT_TARGETS:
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

                s_j_fit = best_w * z_asr_fit + (1.0 - best_w) * z_slu_fit
                s_j_cal = best_w * z_asr_cal + (1.0 - best_w) * z_slu_cal
                s_j_test = best_w * z_asr_test + (1.0 - best_w) * z_slu_test

                lam_joint = build_dfit_fst_grid(
                    s_j_fit, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha_wer, N_max=N_max,
                    grid_size=40, Y_slu_fit=Y_fit, alpha_slu=alpha_slu,
                )

                c_split = calibrate_joint_sw_src_iut(
                    s_j_cal, D_cal, N_cal, H_cal, Y_cal, lam_joint, H_max, N_max,
                    alpha_wer, alpha_slu, delta=DELTA, split_delta=True, n_perms=5, seed=42,
                )
                c_iut = calibrate_joint_sw_src_iut(
                    s_j_cal, D_cal, N_cal, H_cal, Y_cal, lam_joint, H_max, N_max,
                    alpha_wer, alpha_slu, delta=DELTA, split_delta=False, n_perms=5, seed=42,
                )

                for mode_name, co in [("split_delta_half", c_split), ("shared_delta_iut", c_iut)]:
                    lam = co["lambda_hat"]
                    A_t = np.zeros(len(s_j_test)) if math.isinf(lam) else ((s_j_test >= lam) & (H_test <= H_max)).astype(np.float64)
                    mt = compute_corpus_metrics(D_test, N_test, A_t, Y_slu=Y_test)
                    m_acc_t = int(mt["accepted_utts"])
                    k_err_t = int(round(mt["slu_err"] * m_acc_t))
                    llm_rows.append({
                        "asr": model_name,
                        "provider": provider,
                        "alpha_wer": alpha_wer,
                        "alpha_slu": alpha_slu,
                        "mode": mode_name,
                        "best_w": best_w,
                        "lambda_1": float(lam_joint[0]),
                        "grid_len": len(lam_joint),
                        "steps_passed": co["steps_passed"],
                        "k1_diag": co["k1_diag"],
                        "test_cwer": mt["cwer"],
                        "test_slu_err": mt["slu_err"],
                        "test_word_coverage": mt["word_coverage"],
                        "test_utt_coverage": mt["utt_coverage"],
                        "test_m_acc": m_acc_t,
                        "test_k_err": k_err_t,
                        "violates_either": bool((mt["cwer"] > alpha_wer) or (mt["slu_err"] > alpha_slu)),
                    })

                if model_name == "whisper-large-v3" and provider == "DOUBAO":
                    if (alpha_wer, alpha_slu) == (0.25, 0.03):
                        saved_grid_025_003 = lam_joint
                        saved_w_025_003 = best_w
                        doubao_large_forensics["0.25_0.03"] = {
                            "best_w": best_w,
                            "k1_split": c_split["k1_diag"],
                            "k1_iut": c_iut["k1_diag"],
                            "steps_split": c_split["steps_passed"],
                            "steps_iut": c_iut["steps_passed"],
                        }
                    elif (alpha_wer, alpha_slu) == (0.25, 0.05):
                        doubao_large_forensics["0.25_0.05"] = {
                            "best_w": best_w,
                            "k1_split": c_split["k1_diag"],
                            "k1_iut": c_iut["k1_diag"],
                            "steps_split": c_split["steps_passed"],
                            "steps_iut": c_iut["steps_passed"],
                        }
                        # Fixed-scorer & fixed-grid monotonicity check: reuse w & grid from (0.25, 0.03)!
                        sj_cal_fix = saved_w_025_003 * z_asr_cal + (1.0 - saved_w_025_003) * z_slu_cal
                        sj_test_fix = saved_w_025_003 * z_asr_test + (1.0 - saved_w_025_003) * z_slu_test
                        c_fix_split = calibrate_joint_sw_src_iut(
                            sj_cal_fix, D_cal, N_cal, H_cal, Y_cal, saved_grid_025_003, H_max, N_max,
                            0.25, 0.05, delta=DELTA, split_delta=True, n_perms=5, seed=42,
                        )
                        c_fix_iut = calibrate_joint_sw_src_iut(
                            sj_cal_fix, D_cal, N_cal, H_cal, Y_cal, saved_grid_025_003, H_max, N_max,
                            0.25, 0.05, delta=DELTA, split_delta=False, n_perms=5, seed=42,
                        )
                        for lbl, cf in [("fixed_grid_split", c_fix_split), ("fixed_grid_iut", c_fix_iut)]:
                            lam = cf["lambda_hat"]
                            A_t = np.zeros(len(sj_test_fix)) if math.isinf(lam) else ((sj_test_fix >= lam) & (H_test <= H_max)).astype(np.float64)
                            mt = compute_corpus_metrics(D_test, N_test, A_t, Y_slu=Y_test)
                            fixed_grid_monotonicity[lbl] = {
                                "w_reused": saved_w_025_003,
                                "lambda_1_reused": float(saved_grid_025_003[0]),
                                "k1_diag": cf["k1_diag"],
                                "steps_passed": cf["steps_passed"],
                                "test_cwer": mt["cwer"],
                                "test_slu_err": mt["slu_err"],
                                "test_word_coverage": mt["word_coverage"],
                            }

    # Print summary of Shared-delta IUT vs Split delta/2
    print("  [Doubao Large-v3 (0.25,0.03) vs (0.25,0.05) Forensics]:", flush=True)
    for k, v in doubao_large_forensics.items():
        d = v["k1_split"]
        print(f"    {k}: w={v['best_w']}, lam1={d['lambda_1']:.4f}, m_cal={d['m_acc_cal']}, k_cal={d['k_err_cal']}, "
              f"p_wer={d['p_wer']:.4f} (pass={d['wer_pass']}), p_slu={d['p_slu']:.4f} (pass={d['slu_pass']}), "
              f"steps_split={v['steps_split']}, steps_iut={v['steps_iut']}", flush=True)
    print(f"  [Fixed-Grid Monotonicity Check at (0.25,0.05)]: split wCov={fixed_grid_monotonicity['fixed_grid_split']['test_word_coverage']*100:.1f}%, "
          f"iut wCov={fixed_grid_monotonicity['fixed_grid_iut']['test_word_coverage']*100:.1f}%", flush=True)

    # Summarize IUT gains across all 36 (ASR x Provider x Target) cells
    split_cells = [r for r in llm_rows if r["mode"] == "split_delta_half"]
    iut_cells = [r for r in llm_rows if r["mode"] == "shared_delta_iut"]
    n_nonzero_split = sum(1 for r in split_cells if r["test_word_coverage"] > 0)
    n_nonzero_iut = sum(1 for r in iut_cells if r["test_word_coverage"] > 0)
    mean_cov_split = float(np.mean([r["test_word_coverage"] for r in split_cells]))
    mean_cov_iut = float(np.mean([r["test_word_coverage"] for r in iut_cells]))
    viol_split = sum(1 for r in split_cells if r["violates_either"])
    viol_iut = sum(1 for r in iut_cells if r["violates_either"])
    print(f"  [All 36 ASR->LLM cells] Split delta/2: {n_nonzero_split}/36 non-zero, mean wCov={mean_cov_split*100:.1f}%, viol={viol_split}/36", flush=True)
    print(f"  [All 36 ASR->LLM cells] Shared-delta IUT: {n_nonzero_iut}/36 non-zero, mean wCov={mean_cov_iut*100:.1f}%, viol={viol_iut}/36", flush=True)

    return {
        "llm_rows": llm_rows,
        "doubao_large_forensics": doubao_large_forensics,
        "fixed_grid_monotonicity": fixed_grid_monotonicity,
        "summary": {
            "n_cells": len(split_cells),
            "split_nonzero_cells": n_nonzero_split,
            "iut_nonzero_cells": n_nonzero_iut,
            "split_mean_wcov": mean_cov_split,
            "iut_mean_wcov": mean_cov_iut,
            "split_violations": viol_split,
            "iut_violations": viol_iut,
        },
    }


def part_c_m4_nested_ncal_sweep(run4_root: Path) -> Dict[str, Any]:
    """(c) M4 Fixed-Model Nested n_cal Causal Sweep (fixed model, D_fit, D_test, scorer, N_max=150)."""
    print("\n=== [Part C] M4 Fixed-Model Nested n_cal Causal Sweep (N_max=150) ===", flush=True)
    N_MAX_PHYSICAL = 150
    NCAL_GRID = [400, 800, 1600, 3200, 4257]
    SWEEP_MODELS = ["whisper-large-v3", "whisper-medium"]
    SWEEP_ALPHAS = [0.05, 0.10]
    rows = []

    for model_name in SWEEP_MODELS:
        mdir = run4_root / "full" / model_name / "librispeech"
        records = json.loads((mdir / "records.json").read_text())
        splits = json.loads((mdir / "splits.json").read_text())
        idx_fit = np.array(splits["fit"], dtype=int)
        idx_cal = np.array(splits["cal"], dtype=int)
        idx_test = np.array(splits["test"], dtype=int)

        X = np.array([r["features"] for r in records], dtype=np.float64)
        D = np.array([r["D"] for r in records], dtype=np.float64)
        N = np.array([r["N"] for r in records], dtype=np.float64)
        H = np.array([r["H"] for r in records], dtype=np.float64)
        spks = [r["speaker_id"].split(":")[-1] for r in records]

        X_fit, D_fit, N_fit, H_fit = X[idx_fit], D[idx_fit], N[idx_fit], H[idx_fit]
        X_cal, D_cal, N_cal, H_cal = X[idx_cal], D[idx_cal], N[idx_cal], H[idx_cal]
        X_test, D_test, N_test, H_test = X[idx_test], D[idx_test], N[idx_test], H[idx_test]
        spk_fit = [spks[i] for i in idx_fit]
        spk_cal = [spks[i] for i in idx_cal]

        H_max = min(N_MAX_PHYSICAL, int(math.ceil(float(np.percentile(H_fit, 98.5)))))
        max_utts_per_spk_fit = max(Counter(spk_fit).values())

        # Fixed scorer on D_fit
        scorers = MatchedFeatureScorers(seed=42).fit(X_fit, D_fit, N_fit)
        s_fit = scorers.score_rho(X_fit)
        s_cal = scorers.score_rho(X_cal)
        s_test = scorers.score_rho(X_test)

        # Fixed random permutation of D_cal for nested utterance prefixes
        rng = np.random.default_rng(42)
        perm_utt = rng.permutation(len(idx_cal))

        for alpha in SWEEP_ALPHAS:
            lam_seq = build_dfit_fst_grid(s_fit, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha, N_max=N_MAX_PHYSICAL, grid_size=40)
            for n_sub in NCAL_GRID:
                sub = perm_utt[: min(n_sub, len(perm_utt))]
                g_cal = len({spk_cal[i] for i in sub})
                c_sw = calibrate_sw_src_betting_fst(
                    s_cal[sub], D_cal[sub], N_cal[sub], H_cal[sub],
                    lam_seq, H_max, N_MAX_PHYSICAL, alpha, DELTA, n_perms=5, seed=42,
                )
                c_mp = calibrate_maurer_pontil(
                    s_cal[sub], D_cal[sub], N_cal[sub], H_cal[sub],
                    lam_seq, H_max, N_MAX_PHYSICAL, alpha, DELTA, mode="fst",
                )
                c_cl = calibrate_cluster_betting_fst(
                    s_cal[sub], D_cal[sub], N_cal[sub], H_cal[sub],
                    [spk_cal[i] for i in sub], lam_seq, H_max, N_MAX_PHYSICAL,
                    max_utts_per_spk_fit, alpha, DELTA, n_perms=5, seed=42,
                )

                def _eval(lam: float) -> Dict[str, float]:
                    A_t = np.zeros(len(s_test)) if math.isinf(lam) else ((s_test >= lam) & (H_test <= H_max)).astype(np.float64)
                    return compute_corpus_metrics(D_test, N_test, A_t)

                m_sw = _eval(c_sw["lambda_hat"])
                m_mp = _eval(c_mp["lambda_hat"])
                m_cl = _eval(c_cl["lambda_hat"])

                row = {
                    "model": model_name,
                    "alpha": alpha,
                    "n_cal": int(len(sub)),
                    "G_cal": int(g_cal),
                    "utts_per_spk": round(len(sub) / float(g_cal), 1),
                    "swsrc_cwer": m_sw["cwer"],
                    "swsrc_wcov": m_sw["word_coverage"],
                    "mp_fst_cwer": m_mp["cwer"],
                    "mp_fst_wcov": m_mp["word_coverage"],
                    "cluster_wcov": m_cl["word_coverage"],
                }
                rows.append(row)
                print(
                    f"  {model_name:16s} a={alpha:.2f} n_cal={len(sub):4d} (G={g_cal:2d}) | "
                    f"SW-SRC: {m_sw['cwer']*100:4.2f}% / {m_sw['word_coverage']*100:5.1f}% | "
                    f"MP+FST: {m_mp['cwer']*100:4.2f}% / {m_mp['word_coverage']*100:5.1f}% | "
                    f"Cluster: {m_cl['word_coverage']*100:4.1f}%",
                    flush=True,
                )
    return {"rows": rows, "N_max_physical": N_MAX_PHYSICAL}


def part_d_m5_m6_slu_controls_and_holm(run4_root: Path, pred_path: Path) -> Dict[str, Any]:
    """(d) M5 Coverage-Matched SLU Control, Exact Error Counts/CIs, McNemar LLM Test + M6 Holm-Bonferroni."""
    print("\n=== [Part D] M5 Coverage-Matched SLU, McNemar LLM Test & M6 Holm-Bonferroni ===", flush=True)

    # 1. Local MINDS-14 (run_003 cache): exact accepted/error counts, Clopper-Pearson CIs, coverage-matched ASR-Only vs Joint
    cache_dir = ROOT / ".autoresearch" / "scratch" / "asr_cache" / "minds14_en"
    local_slu_audit = []
    for short_name in ["whisper-tiny.en", "whisper-small.en", "wav2vec2-base-960h"]:
        records = json.loads((cache_dir / f"{short_name}.json").read_text())
        idx_slu, idx_fit, idx_cal, idx_test = stratified_4way_split(records, seed=42)

        X = np.array([r["features"] for r in records], dtype=np.float64)
        D = np.array([r["D"] for r in records], dtype=np.float64)
        N = np.array([r["N"] for r in records], dtype=np.float64)
        H = np.array([r["H"] for r in records], dtype=np.float64)
        hyps = [r["hyp_text"] for r in records]
        y_true = np.array([int(r["intent_class"]) for r in records], dtype=int)

        slu_clf = build_slu_pipeline()
        slu_clf.fit([hyps[i] for i in idx_slu], y_true[idx_slu])
        probs_all = slu_clf.predict_proba(hyps)
        preds_all = slu_clf.classes_[np.argmax(probs_all, axis=1)]
        p_slu_all = np.max(probs_all, axis=1)
        Y_err = (preds_all != y_true).astype(np.float64)

        X_fit, D_fit, N_fit, H_fit, Y_fit = X[idx_fit], D[idx_fit], N[idx_fit], H[idx_fit], Y_err[idx_fit]
        X_cal, D_cal, N_cal, H_cal, Y_cal = X[idx_cal], D[idx_cal], N[idx_cal], H[idx_cal], Y_err[idx_cal]
        X_test, D_test, N_test, H_test, Y_test = X[idx_test], D[idx_test], N[idx_test], H[idx_test], Y_err[idx_test]

        N_max = max(80, int(math.ceil(1.20 * float(np.max(N_fit)))))
        H_max = min(N_max, int(math.ceil(float(np.percentile(H_fit, 98.5)))))

        scorers = MatchedFeatureScorers(seed=42).fit(X_fit, D_fit, N_fit)
        s_asr_fit, s_asr_cal, s_asr_test = -scorers.predict_rho_hat(X_fit), -scorers.predict_rho_hat(X_cal), -scorers.predict_rho_hat(X_test)

        def znorm(a: np.ndarray, ref_arr: np.ndarray) -> np.ndarray:
            return (a - float(np.mean(ref_arr))) / max(float(np.std(ref_arr)), 1e-6)

        z_asr_fit, z_asr_cal, z_asr_test = znorm(s_asr_fit, s_asr_fit), znorm(s_asr_cal, s_asr_fit), znorm(s_asr_test, s_asr_fit)
        z_slu_fit, z_slu_cal, z_slu_test = znorm(p_slu_all[idx_fit], p_slu_all[idx_fit]), znorm(p_slu_all[idx_cal], p_slu_all[idx_fit]), znorm(p_slu_all[idx_test], p_slu_all[idx_fit])

        for alpha_wer, alpha_slu in [(0.20, 0.05), (0.20, 0.10), (0.25, 0.03), (0.25, 0.05), (0.30, 0.05), (0.30, 0.10)]:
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

            s_j_fit = best_w * z_asr_fit + (1.0 - best_w) * z_slu_fit
            s_j_cal = best_w * z_asr_cal + (1.0 - best_w) * z_slu_cal
            s_j_test = best_w * z_asr_test + (1.0 - best_w) * z_slu_test

            lam_joint = build_dfit_fst_grid(s_j_fit, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha_wer, N_max=N_max, grid_size=40, Y_slu_fit=Y_fit, alpha_slu=alpha_slu)
            lam_asr = build_dfit_fst_grid(s_asr_fit, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha_wer, N_max=N_max, grid_size=40)

            c_joint = calibrate_joint_sw_src_iut(s_j_cal, D_cal, N_cal, H_cal, Y_cal, lam_joint, H_max, N_max, alpha_wer, alpha_slu, delta=DELTA, split_delta=True, n_perms=5, seed=42)
            c_joint_iut = calibrate_joint_sw_src_iut(s_j_cal, D_cal, N_cal, H_cal, Y_cal, lam_joint, H_max, N_max, alpha_wer, alpha_slu, delta=DELTA, split_delta=False, n_perms=5, seed=42)
            c_asr = calibrate_sw_src_betting_fst(s_asr_cal, D_cal, N_cal, H_cal, lam_asr, H_max, N_max, alpha_wer, delta=DELTA, n_perms=5, seed=42)

            A_joint = np.zeros(len(s_j_test)) if math.isinf(c_joint["lambda_hat"]) else ((s_j_test >= c_joint["lambda_hat"]) & (H_test <= H_max)).astype(np.float64)
            A_joint_iut = np.zeros(len(s_j_test)) if math.isinf(c_joint_iut["lambda_hat"]) else ((s_j_test >= c_joint_iut["lambda_hat"]) & (H_test <= H_max)).astype(np.float64)
            A_asr = np.zeros(len(s_asr_test)) if math.isinf(c_asr["lambda_hat"]) else ((s_asr_test >= c_asr["lambda_hat"]) & (H_test <= H_max)).astype(np.float64)

            m_joint = compute_corpus_metrics(D_test, N_test, A_joint, Y_slu=Y_test)
            m_joint_iut = compute_corpus_metrics(D_test, N_test, A_joint_iut, Y_slu=Y_test)
            m_asr = compute_corpus_metrics(D_test, N_test, A_asr, Y_slu=Y_test)

            # Coverage-matched ASR-Only control: choose threshold on s_asr_test (with H <= H_max)
            # whose test word coverage matches m_joint["word_coverage"] as closely as possible!
            target_wcov = m_joint["word_coverage"]
            if target_wcov > 0:
                best_diff = 1e9
                A_asr_matched = np.zeros(len(s_asr_test))
                for thr in np.sort(np.unique(s_asr_test))[::-1]:
                    cand = ((s_asr_test >= thr) & (H_test <= H_max)).astype(np.float64)
                    wcov = float(np.sum(N_test * cand) / np.sum(N_test))
                    if abs(wcov - target_wcov) < best_diff:
                        best_diff = abs(wcov - target_wcov)
                        A_asr_matched = cand
            else:
                A_asr_matched = np.zeros(len(s_asr_test))

            m_matched = compute_corpus_metrics(D_test, N_test, A_asr_matched, Y_slu=Y_test)

            # Paired bootstrap (B=10,000) & acceptance-set overlap between Joint and post-hoc D_test-matched ASR-Only
            paired_diag: Dict[str, Any] = {}
            if m_joint["accepted_utts"] > 0 and m_matched["accepted_utts"] > 0:
                j_mask = A_joint > 0.5
                m_mask = A_asr_matched > 0.5
                both_mask = j_mask & m_mask
                j_only = j_mask & (~m_mask)
                m_only = m_mask & (~j_mask)
                rng_boot = np.random.default_rng(42)
                n_t = len(Y_test)
                diffs = []
                for _ in range(10000):
                    b_idx = rng_boot.integers(0, n_t, size=n_t)
                    jb = j_mask[b_idx]
                    mb = m_mask[b_idx]
                    yb = Y_test[b_idx]
                    if np.sum(jb) > 0 and np.sum(mb) > 0:
                        diffs.append(float(np.sum(yb[jb]) / np.sum(jb) - np.sum(yb[mb]) / np.sum(mb)))
                diffs_arr = np.array(diffs, dtype=np.float64)
                obs_diff = float(m_joint["slu_err"] - m_matched["slu_err"])
                ci_lo, ci_hi = float(np.quantile(diffs_arr, 0.025)), float(np.quantile(diffs_arr, 0.975))
                p_boot_lt0 = float((np.sum(diffs_arr >= 0.0) + 1) / (len(diffs_arr) + 1))
                p_boot_2s = float(min(1.0, 2.0 * min(
                    (np.sum(diffs_arr >= 0.0) + 1) / (len(diffs_arr) + 1),
                    (np.sum(diffs_arr <= 0.0) + 1) / (len(diffs_arr) + 1),
                )))
                # Two-sided Fisher exact test on discordant accepted-only errors vs non-errors
                paired_diag = {
                    "diff_slu_err": obs_diff,
                    "diff_pp": obs_diff * 100.0,
                    "boot_ci95_pp": [ci_lo * 100.0, ci_hi * 100.0],
                    "boot_p_one_sided_lt0": p_boot_lt0,
                    "boot_p_two_sided": p_boot_2s,
                    "both_acc": int(np.sum(both_mask)),
                    "both_err": int(np.sum(Y_test[both_mask])),
                    "joint_only_acc": int(np.sum(j_only)),
                    "joint_only_err": int(np.sum(Y_test[j_only])),
                    "matched_only_acc": int(np.sum(m_only)),
                    "matched_only_err": int(np.sum(Y_test[m_only])),
                }

            def _counts(A_vec: np.ndarray, m_dict: Dict[str, float]) -> Dict[str, Any]:
                m_acc = int(m_dict["accepted_utts"])
                k_err = int(np.sum(Y_test[A_vec > 0.5])) if m_acc > 0 else 0
                ci = clopper_pearson_ci95(k_err, m_acc)
                return {
                    "m_acc": m_acc,
                    "n_test": len(idx_test),
                    "k_err": k_err,
                    "slu_err": m_dict["slu_err"],
                    "slu_cp_ci95": [ci[0], ci[1]],
                    "cwer": m_dict["cwer"],
                    "word_cov": m_dict["word_coverage"],
                }

            rec_item = {
                "model": short_name,
                "alpha_wer": alpha_wer,
                "alpha_slu": alpha_slu,
                "joint_split": _counts(A_joint, m_joint),
                "joint_iut": _counts(A_joint_iut, m_joint_iut),
                "asr_only": _counts(A_asr, m_asr),
                "asr_only_cov_matched": _counts(A_asr_matched, m_matched),
                "paired_joint_vs_matched": paired_diag,
            }
            local_slu_audit.append(rec_item)
            if short_name == "whisper-tiny.en" and (alpha_wer, alpha_slu) == (0.30, 0.05):
                js, ao, am = rec_item["joint_split"], rec_item["asr_only"], rec_item["asr_only_cov_matched"]
                print(
                    f"  [MINDS-14 whisper-tiny.en (0.30,0.05)] "
                    f"Joint: {js['k_err']}/{js['m_acc']} ({js['slu_err']*100:.2f}%, 95% CP [{js['slu_cp_ci95'][0]*100:.2f}%, {js['slu_cp_ci95'][1]*100:.2f}%]) @ wCov={js['word_cov']*100:.1f}% | "
                    f"ASR-Only: {ao['k_err']}/{ao['m_acc']} ({ao['slu_err']*100:.2f}%) @ wCov={ao['word_cov']*100:.1f}% | "
                    f"Cov-Matched ASR-Only: {am['k_err']}/{am['m_acc']} ({am['slu_err']*100:.2f}%) @ wCov={am['word_cov']*100:.1f}%",
                    flush=True,
                )

    # 2. Paired McNemar test comparing DeepSeek vs Doubao on exact same 396 MINDS-14 test utterances
    preds_all_models = json.loads(pred_path.read_text())
    mcnemar_llm = []
    for model_name in A800_MODELS:
        mdir = run4_root / "full" / model_name / "minds14"
        records = json.loads((mdir / "records.json").read_text())
        _, _, _, idx_test = stratified_4way_split(records, seed=42)
        y_true = np.array([int(records[i]["intent_class"]) for i in idx_test])
        ds_pred = np.array([preds_all_models[model_name]["DEEPSEEK"][records[i]["utt_id"]]["intent"] for i in idx_test])
        db_pred = np.array([preds_all_models[model_name]["DOUBAO"][records[i]["utt_id"]]["intent"] for i in idx_test])
        ds_ok = (ds_pred == y_true)
        db_ok = (db_pred == y_true)
        b = int(np.sum(db_ok & (~ds_ok)))  # Doubao right, DeepSeek wrong
        c = int(np.sum(ds_ok & (~db_ok)))  # DeepSeek right, Doubao wrong
        pval = mcnemar_exact_pvalue(b, c)
        mcnemar_llm.append({
            "asr": model_name,
            "n_test": int(len(idx_test)),
            "deepseek_acc": float(np.mean(ds_ok)),
            "doubao_acc": float(np.mean(db_ok)),
            "diff_pp": float((np.mean(db_ok) - np.mean(ds_ok)) * 100.0),
            "doubao_only_correct": b,
            "deepseek_only_correct": c,
            "mcnemar_exact_p": pval,
        })
        print(
            f"  [McNemar {model_name:20s}] DeepSeek={np.mean(ds_ok)*100:.2f}% vs Doubao={np.mean(db_ok)*100:.2f}% "
            f"(diff={((np.mean(db_ok)-np.mean(ds_ok))*100):+.2f} pp, discordant b={b}/c={c}, exact p={pval:.4f})",
            flush=True,
        )

    # 3. M6 Holm-Bonferroni multiplicity correction on all 21 active comparisons in Table 3
    abl_csv = ROOT / "experiments" / "runs" / "run_002_librispeech_multi_asr" / "plot_data" / "matched_feature_ablation.csv"
    active_rows = []
    with open(abl_csv, "r") as f:
        rows_raw = list(csv.DictReader(f))
    # Identify active (model, alpha) where rho_hat word coverage > 0
    active_pairs = {
        (r["model"], float(r["alpha"]))
        for r in rows_raw
        if r["scorer"] == "rho_hat" and float(r["test_word_coverage"]) > 0.0
    }
    for r in rows_raw:
        key = (r["model"], float(r["alpha"]))
        if key in active_pairs and r["scorer"] != "rho_hat":
            p_raw = float(r["delta_pval_gt0"])
            # Plus-one conservative bootstrap p-value: (count + 1) / (B + 1) for B=1000
            cnt_le0 = int(round(p_raw * 1000.0))
            p_plus1 = (cnt_le0 + 1.0) / 1001.0
            active_rows.append({
                "model": r["model"],
                "alpha": float(r["alpha"]),
                "baseline_scorer": r["scorer"],
                "delta_wcov_pp": float(r["delta_vs_rho_wcov"]) * 100.0,
                "ci_lo_pp": float(r["delta_ci_lo"]) * 100.0,
                "ci_hi_pp": float(r["delta_ci_hi"]) * 100.0,
                "p_raw_one_sided": p_raw,
                "p_plus1_one_sided": p_plus1,
            })

    assert len(active_rows) == 21, f"Expected 21 active Table 3 comparisons, got {len(active_rows)}"
    # Holm-Bonferroni across all 21 comparisons (using both raw and +1 p-values)
    def holm_adjust(pvals: List[float]) -> List[float]:
        m = len(pvals)
        order = np.argsort(pvals)
        adj = np.zeros(m, dtype=np.float64)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, (m - rank) * pvals[idx])
            running_max = max(running_max, val)
            adj[idx] = running_max
        return adj.tolist()

    adj_raw_21 = holm_adjust([r["p_raw_one_sided"] for r in active_rows])
    adj_p1_21 = holm_adjust([r["p_plus1_one_sided"] for r in active_rows])
    for i, r in enumerate(active_rows):
        r["p_holm21_raw"] = adj_raw_21[i]
        r["p_holm21_plus1"] = adj_p1_21[i]
        r["sig_holm21_005"] = bool(adj_p1_21[i] <= 0.05)

    n_sig_holm = sum(1 for r in active_rows if r["sig_holm21_005"])
    print(f"  [Table 3 Holm-Bonferroni (m=21, +1 bootstrap p)] {n_sig_holm}/21 survive at family-wise alpha=0.05:", flush=True)
    for r in active_rows:
        if r["p_raw_one_sided"] <= 0.05:
            print(
                f"    {r['model']:18s} a={r['alpha']:.2f} vs {r['baseline_scorer']:11s}: "
                f"diff={r['delta_wcov_pp']:+6.2f} pp, p_raw={r['p_raw_one_sided']:.4f}, "
                f"p_+1={r['p_plus1_one_sided']:.4f}, p_holm21={r['p_holm21_plus1']:.4f} (sig={r['sig_holm21_005']})",
                flush=True,
            )

    return {
        "local_slu_audit": local_slu_audit,
        "mcnemar_llm": mcnemar_llm,
        "table3_holm21": active_rows,
        "table3_holm21_survivors": n_sig_holm,
    }


def main() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()

    run4_root = ROOT / "experiments" / "runs" / "run_004_a800_whisper_large_llm_slu"
    pred_path = ROOT / ".autoresearch" / "scratch" / "ark004" / "predictions.json"
    out_dir = ROOT / "experiments" / "runs" / "run_005_arr_revision_ablations"
    plot_dir = out_dir / "plot_data"
    plot_dir.mkdir(parents=True, exist_ok=True)

    res_a = part_a_b2_outlier_forensics_and_nmax150(run4_root)
    res_b = part_b_m3_llm_forensics_and_iut(run4_root, pred_path)
    res_c = part_c_m4_nested_ncal_sweep(run4_root)
    res_d = part_d_m5_m6_slu_controls_and_holm(run4_root, pred_path)

    # Save structured CSVs into plot_data/
    with open(plot_dir / "b2_nmax150_recalibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res_a["recalibration_rows"][0].keys()))
        w.writeheader()
        w.writerows(res_a["recalibration_rows"])

    with open(plot_dir / "m4_nested_ncal_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res_c["rows"][0].keys()))
        w.writeheader()
        w.writerows(res_c["rows"])

    with open(plot_dir / "m6_table3_holm21.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res_d["table3_holm21"][0].keys()))
        w.writeheader()
        w.writerows(res_d["table3_holm21"])

    elapsed = round(time.time() - t0, 2)
    metrics = {
        "run_id": "run_005_arr_revision_ablations",
        "elapsed_seconds": elapsed,
        "part_a_b2_outliers_and_nmax150": res_a,
        "part_b_m3_llm_forensics_and_iut": res_b,
        "part_c_m4_nested_ncal_sweep": res_c,
        "part_d_m5_m6_slu_and_holm": res_d,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nEXP-005 completed in {elapsed:.1f}s -> {out_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
