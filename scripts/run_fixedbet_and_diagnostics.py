"""Run 009: Zero-GPU P1 Fixed-Bet Ablation & Empirical Diagnostics for SW-SRC.

Computes strictly from existing sealed datasets/caches and exact DGP:
1. P1.4 + P1.9: Matched same-gate, same-grid ablation comparing Adaptive Kelly (R=5, R=1),
   valid Fixed-Bet martingales (bet_frac in {0.90, 0.50, 0.25} of 1/mu_0; note 0.90/mu_0 is
   identically prod_i (1 - 0.9 Z_i / D_cap)), Maurer-Pontil + FST, and Hoeffding + FST
   across: (a) 5,000-trial MC PAC (+ 5 independent 200k-draw population replications & oracle
   risk margin), (b) Noisy LibriSpeech (1,990 clips, 16 cells), and (c) Full LibriSpeech
   (11,126 clips, N_max=150, 12 cells).
2. P1.5: 900-speaker Cluster Betting-FST overlap with Accept-All compliance (genuine binding
   rescues vs compliant-already certifications) from run_007 partB/cells.csv.
3. P1.6: Real SLURP per-pipeline count-matched SLU error breakdown and exact 8-unseen-intent
   audit from run_007 partA artifacts and data/slurp.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from proofs.verify_proofs import _sample_synthetic_asr_corpus
from src.run_exp002_librispeech import speaker_grouped_3way_split
from src.sw_src_core import (
    MatchedFeatureScorers,
    build_dfit_fst_grid,
    calibrate_hoeffding_fst,
    calibrate_maurer_pontil,
    calibrate_sw_src_betting_fst,
)


def calibrate_fixed_bet_fst(
    s_cal: np.ndarray,
    D_cal: np.ndarray,
    N_cal: np.ndarray,
    H_cal: np.ndarray,
    lambda_seq: Sequence[float],
    H_max: int,
    N_max: int,
    alpha: float,
    delta: float,
    bet_frac: float = 0.90,
) -> Dict[str, Any]:
    """Valid fixed-bet martingale FST under identical gate & grid.

    For constant gamma = bet_frac / mu_0 (0 < bet_frac < 1),
      1 + gamma (U_i - mu_0) = 1 - bet_frac * Z_i / D_cap >= 1 - bet_frac > 0,
    where D_cap = max(N_max, H_max). Order-invariant (permutation independent)!
    Under H0: E[Z_i] > 0, E[prod_i (1 - bet_frac * Z_i / D_cap)] <= 1.
    """
    D_cap = float(max(N_max, H_max))
    lambda_hat = math.inf
    steps_passed = 0
    for lam in lambda_seq:
        A = ((s_cal >= lam) & (H_cal <= H_max)).astype(np.float64)
        Z = (D_cal - alpha * N_cal) * A
        factors = 1.0 - (bet_frac * Z / D_cap)
        if np.any(factors <= 0.0):
            break
        logK = float(np.sum(np.log(factors)))
        K = math.exp(min(logK, 700.0))
        pval = min(1.0, 1.0 / K) if K > 0 else 1.0
        if pval <= delta:
            lambda_hat = float(lam)
            steps_passed += 1
        else:
            break
    return {"lambda_hat": lambda_hat, "steps_passed": steps_passed}


def eval_test_cwer_cov(
    s_test: np.ndarray,
    D_test: np.ndarray,
    N_test: np.ndarray,
    H_test: np.ndarray,
    lam: float,
    H_max: int,
) -> Tuple[float, float, float]:
    if math.isinf(lam):
        return 0.0, 0.0, 0.0
    A = (s_test >= lam) & (H_test <= H_max)
    acc_n = float(np.sum(N_test[A]))
    if acc_n <= 0:
        return 0.0, 0.0, 0.0
    cwer = float(np.sum(D_test[A]) / acc_n)
    cov_w = float(acc_n / np.sum(N_test))
    cov_u = float(np.mean(A))
    return cwer, cov_w, cov_u


def run_mc_fixedbet_and_pop_audit() -> Dict[str, Any]:
    """5,000-trial MC PAC matched Fixed-Bet vs Kelly (R=1, R=5) + 5x 200k population stability."""
    seed = 42
    n_trials = 5000
    n_cal = 800
    alpha = 0.10
    delta = 0.05
    N_max = 50
    H_max = 50

    rng = np.random.default_rng(seed)
    d_fit = _sample_synthetic_asr_corpus(rng, n=1000)
    d_pop = _sample_synthetic_asr_corpus(rng, n=200000)
    lambda_seq = build_dfit_fst_grid(
        d_fit["s"], d_fit["D"], d_fit["N"], d_fit["H"],
        H_max=H_max, alpha=alpha, N_max=N_max, grid_size=30,
    )

    # Precompute population cWER & word_cov along lambda_seq for primary 200k + 5 independent 200k reps
    pop_reps = [d_pop] + [_sample_synthetic_asr_corpus(np.random.default_rng(9000 + r), n=200000) for r in range(5)]
    grid_evals = []
    for k, lam in enumerate(lambda_seq):
        cwers, covs = [], []
        for rep in pop_reps:
            c, w, _ = eval_test_cwer_cov(rep["s"], rep["D"], rep["N"], rep["H"], float(lam), H_max)
            cwers.append(c)
            covs.append(w)
        grid_evals.append({
            "k": k + 1,
            "lambda": float(lam),
            "primary_cwer": cwers[0],
            "primary_cov_w": covs[0],
            "rep5_cwer_mean": float(np.mean(cwers[1:])),
            "rep5_cwer_sd": float(np.std(cwers[1:], ddof=1)),
            "rep5_cwer_min": float(np.min(cwers[1:])),
            "rep5_cwer_max": float(np.max(cwers[1:])),
            "rep5_cov_w_mean": float(np.mean(covs[1:])),
            "rep5_cov_w_sd": float(np.std(covs[1:], ddof=1)),
        })

    # Identify oracle boundary and nearest unsafe threshold margin
    safe_idx = [g for g in grid_evals if g["primary_cwer"] <= alpha]
    unsafe_idx = [g for g in grid_evals if g["primary_cwer"] > alpha]
    oracle_row = max(safe_idx, key=lambda g: g["primary_cov_w"])
    first_unsafe = unsafe_idx[0] if unsafe_idx else None
    all_reps_agree_boundary = all(
        (g["rep5_cwer_max"] <= alpha if g["primary_cwer"] <= alpha else g["rep5_cwer_min"] > alpha)
        for g in grid_evals
    )

    # Primary lookup
    lam_to_pop = {float(g["lambda"]): (g["primary_cwer"], g["primary_cov_w"]) for g in grid_evals}
    lam_to_pop[math.inf] = (0.0, 0.0)

    methods = [
        "Adaptive Kelly (R=5)",
        "Adaptive Kelly (R=1)",
        "Fixed-Bet (0.90/mu0)",
        "Fixed-Bet (0.50/mu0)",
        "Fixed-Bet (0.25/mu0)",
        "Maurer-Pontil + FST",
        "Hoeffding + FST",
    ]
    viols = {m: 0 for m in methods}
    cov_sum = {m: 0.0 for m in methods}
    cwer_sum = {m: 0.0 for m in methods}
    act_cnt = {m: 0 for m in methods}

    for t in range(n_trials):
        cal = _sample_synthetic_asr_corpus(rng, n=n_cal)
        res = {
            "Adaptive Kelly (R=5)": calibrate_sw_src_betting_fst(
                cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, n_perms=5, seed=seed + t * 37
            ),
            "Adaptive Kelly (R=1)": calibrate_sw_src_betting_fst(
                cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, n_perms=1, seed=seed + t * 37
            ),
            "Fixed-Bet (0.90/mu0)": calibrate_fixed_bet_fst(
                cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, bet_frac=0.90
            ),
            "Fixed-Bet (0.50/mu0)": calibrate_fixed_bet_fst(
                cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, bet_frac=0.50
            ),
            "Fixed-Bet (0.25/mu0)": calibrate_fixed_bet_fst(
                cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, bet_frac=0.25
            ),
            "Maurer-Pontil + FST": calibrate_maurer_pontil(
                cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, mode="fst"
            ),
            "Hoeffding + FST": calibrate_hoeffding_fst(
                cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta
            ),
        }
        for m, out in res.items():
            lh = float(out["lambda_hat"])
            c, w = lam_to_pop[lh]
            if c > alpha:
                viols[m] += 1
            if not math.isinf(lh):
                act_cnt[m] += 1
            cov_sum[m] += w
            cwer_sum[m] += c

    mc_summary = {}
    for m in methods:
        mc_summary[m] = {
            "pac_violation_rate": viols[m] / n_trials,
            "violations": viols[m],
            "active_rate": act_cnt[m] / n_trials,
            "mean_word_coverage": cov_sum[m] / n_trials,
            "mean_pop_cwer": cwer_sum[m] / n_trials,
        }

    return {
        "n_trials": n_trials,
        "n_cal": n_cal,
        "alpha": alpha,
        "delta": delta,
        "oracle_row": oracle_row,
        "first_unsafe_row": first_unsafe,
        "all_5_independent_200k_reps_agree_on_every_grid_classification": all_reps_agree_boundary,
        "methods": mc_summary,
    }


def run_librispeech_fixedbet() -> Dict[str, Any]:
    """Matched same-gate, same-grid Fixed-Bet vs Adaptive Kelly (R=5, R=1) on Noisy & Full LibriSpeech."""
    delta = 0.05
    alphas = [0.05, 0.08, 0.10, 0.15]
    methods = [
        "Adaptive Kelly (R=5)",
        "Adaptive Kelly (R=1)",
        "Fixed-Bet (0.90/mu0)",
        "Fixed-Bet (0.50/mu0)",
        "Fixed-Bet (0.25/mu0)",
        "Maurer-Pontil + FST",
        "Hoeffding + FST",
    ]

    def eval_suite(model_specs: List[Tuple[str, List[Dict[str, Any]], np.ndarray, np.ndarray, np.ndarray, int | None]]) -> Dict[str, Any]:
        cells = []
        agg = {m: {"active": 0, "violations": 0, "cov_w_sum": 0.0, "n_cells": 0} for m in methods}
        for mname, records, idx_fit, idx_cal, idx_test, n_max_override in model_specs:
            X = np.array([r["features"] for r in records], dtype=np.float64)
            D = np.array([r["D"] for r in records], dtype=np.float64)
            N = np.array([r["N"] for r in records], dtype=np.float64)
            H = np.array([r["H"] for r in records], dtype=np.float64)
            X_fit, D_fit, N_fit, H_fit = X[idx_fit], D[idx_fit], N[idx_fit], H[idx_fit]
            X_cal, D_cal, N_cal, H_cal = X[idx_cal], D[idx_cal], N[idx_cal], H[idx_cal]
            X_test, D_test, N_test, H_test = X[idx_test], D[idx_test], N[idx_test], H[idx_test]

            N_max = n_max_override if n_max_override is not None else max(90, int(math.ceil(1.20 * float(np.max(N_fit)))))
            H_max = min(N_max, int(math.ceil(float(np.percentile(H_fit, 98.5)))))

            scorers = MatchedFeatureScorers(seed=42).fit(X_fit, D_fit, N_fit)
            s_fit = scorers.score_rho(X_fit)
            s_cal = scorers.score_rho(X_cal)
            s_test = scorers.score_rho(X_test)

            for alpha in alphas:
                lam_seq = build_dfit_fst_grid(s_fit, D_fit, N_fit, H_fit, H_max=H_max, alpha=alpha, N_max=N_max, grid_size=40)
                outs = {
                    "Adaptive Kelly (R=5)": calibrate_sw_src_betting_fst(s_cal, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, delta, n_perms=5, seed=42),
                    "Adaptive Kelly (R=1)": calibrate_sw_src_betting_fst(s_cal, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, delta, n_perms=1, seed=42),
                    "Fixed-Bet (0.90/mu0)": calibrate_fixed_bet_fst(s_cal, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, delta, bet_frac=0.90),
                    "Fixed-Bet (0.50/mu0)": calibrate_fixed_bet_fst(s_cal, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, delta, bet_frac=0.50),
                    "Fixed-Bet (0.25/mu0)": calibrate_fixed_bet_fst(s_cal, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, delta, bet_frac=0.25),
                    "Maurer-Pontil + FST": calibrate_maurer_pontil(s_cal, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, delta, mode="fst"),
                    "Hoeffding + FST": calibrate_hoeffding_fst(s_cal, D_cal, N_cal, H_cal, lam_seq, H_max, N_max, alpha, delta),
                }
                row = {"model": mname, "alpha": alpha, "N_max": N_max, "H_max": H_max, "methods": {}}
                for m, out in outs.items():
                    cwer, cov_w, cov_u = eval_test_cwer_cov(s_test, D_test, N_test, H_test, float(out["lambda_hat"]), H_max)
                    active = not math.isinf(float(out["lambda_hat"]))
                    viol = active and (cwer > alpha)
                    row["methods"][m] = {"active": active, "violated": viol, "cwer": cwer, "cov_w": cov_w, "cov_u": cov_u}
                    agg[m]["n_cells"] += 1
                    agg[m]["active"] += int(active)
                    agg[m]["violations"] += int(viol)
                    agg[m]["cov_w_sum"] += cov_w
                cells.append(row)

        summary = {}
        for m, st in agg.items():
            summary[m] = {
                "active": st["active"],
                "n_cells": st["n_cells"],
                "violations": st["violations"],
                "mean_cov_w_all_cells": st["cov_w_sum"] / max(1, st["n_cells"]),
            }
        return {"summary": summary, "cells": cells}

    # Suite 1: Noisy LibriSpeech 1,990 (run_002 exact cache)
    noisy_dir = ROOT / ".autoresearch" / "scratch" / "asr_cache" / "librispeech"
    noisy_specs = []
    for mname in ["whisper-small.en", "whisper-base.en", "whisper-tiny.en", "wav2vec2-base-960h"]:
        recs = json.loads((noisy_dir / f"{mname}.json").read_text())
        idx_fit, idx_cal, idx_test = speaker_grouped_3way_split(recs, seed=42)
        noisy_specs.append((mname, recs, idx_fit, idx_cal, idx_test, None))
    noisy_res = eval_suite(noisy_specs)

    # Suite 2: Full LibriSpeech 11,126 under N_max=150 (run_004 exact records & splits)
    full_dir = ROOT / "experiments" / "runs" / "run_004_a800_whisper_large_llm_slu" / "full"
    full_specs = []
    for mname in ["whisper-large-v3", "whisper-medium", "wav2vec2-large-960h"]:
        recs = json.loads((full_dir / mname / "librispeech" / "records.json").read_text())
        splits = json.loads((full_dir / mname / "librispeech" / "splits.json").read_text())
        full_specs.append((
            mname,
            recs,
            np.array(splits["fit"], dtype=int),
            np.array(splits["cal"], dtype=int),
            np.array(splits["test"], dtype=int),
            150,
        ))
    full_res = eval_suite(full_specs)

    return {"noisy_librispeech_16cells": noisy_res, "full_librispeech_nmax150_12cells": full_res}


def run_900spk_overlap_audit() -> Dict[str, Any]:
    """Exact 2x2 overlap of Speaker-Cluster Betting-FST activation vs Accept-All compliance."""
    csv_path = ROOT / "experiments" / "runs" / "run_007_acl_main_boost" / "plot_data" / "partB" / "cells.csv"
    rows = list(csv.DictReader(csv_path.open()))
    # Index Accept-All by (panel, model, split_seed, alpha, g_cal)
    aa_map = {}
    sc_rows = []
    for r in rows:
        key = (r["panel"], r["model"], int(r["split_seed"]), float(r["alpha"]), int(r["g_cal"]))
        if r["method"] == "Accept All":
            aa_map[key] = r
        elif r["method"] == "Speaker-Cluster Betting-FST":
            sc_rows.append((key, r))

    by_alpha_g = defaultdict(lambda: {
        "total": 0,
        "aa_pass": 0,
        "aa_viol": 0,
        "sc_active": 0,
        "sc_viol": 0,
        "sc_active_and_aa_pass": 0,
        "sc_active_and_aa_viol_binding_rescue": 0,
        "binding_rescue_breakdown": Counter(),
        "active_breakdown": Counter(),
    })

    for key, r in sc_rows:
        panel, model, seed, alpha, g_cal = key
        aa = aa_map[key]
        aa_viol = aa["violated"] == "True"
        sc_act = r["active"] == "True"
        sc_viol = r["violated"] == "True"
        bucket = by_alpha_g[(alpha, g_cal)]
        bucket["total"] += 1
        bucket["aa_viol"] += int(aa_viol)
        bucket["aa_pass"] += int(not aa_viol)
        bucket["sc_active"] += int(sc_act)
        bucket["sc_viol"] += int(sc_viol)
        if sc_act and (not aa_viol):
            bucket["sc_active_and_aa_pass"] += 1
            bucket["active_breakdown"][f"{model}|{panel}|aa_pass"] += 1
        elif sc_act and aa_viol:
            bucket["sc_active_and_aa_viol_binding_rescue"] += 1
            bucket["binding_rescue_breakdown"][f"{model}|{panel}"] += 1
            bucket["active_breakdown"][f"{model}|{panel}|binding_rescue"] += 1

    out = {}
    for (alpha, g_cal), st in sorted(by_alpha_g.items()):
        out[f"alpha={alpha:.2f}_G={g_cal}"] = {
            "total": st["total"],
            "aa_pass": st["aa_pass"],
            "aa_viol": st["aa_viol"],
            "sc_active": st["sc_active"],
            "sc_viol": st["sc_viol"],
            "sc_active_on_aa_pass": st["sc_active_and_aa_pass"],
            "sc_active_binding_rescues": st["sc_active_and_aa_viol_binding_rescue"],
            "binding_rescue_breakdown": dict(st["binding_rescue_breakdown"]),
            "active_breakdown": dict(st["active_breakdown"]),
        }
    return out


def run_slurp_pipeline_and_intents_audit() -> Dict[str, Any]:
    """Per-pipeline SLURP count-matched breakdown + exact 8-unseen-intent audit."""
    r7 = ROOT / "experiments" / "runs" / "run_007_acl_main_boost"
    # 1. Unseen intents in data/slurp.json
    slurp_data = json.loads((r7 / "data" / "slurp.json").read_text())
    split_intents = defaultdict(Counter)
    records = slurp_data["records"] if isinstance(slurp_data, dict) and "records" in slurp_data else slurp_data
    for rec in records:
        sp = rec.get("split") or rec.get("fold")
        intent = rec.get("intent")
        split_intents[sp][intent] += 1

    all_intents = set()
    for c in split_intents.values():
        all_intents.update(c.keys())
    train_key = next((k for k in split_intents if "train" in str(k).lower() or "slu" in str(k).lower()), None)
    train_intents = set(split_intents[train_key].keys()) if train_key else set()
    unseen_intents = sorted(all_intents - train_intents)
    unseen_by_split = {
        str(sp): {
            "total_clips": sum(c.values()),
            "unseen_intent_clips": sum(c[i] for i in unseen_intents),
            "unseen_intents_present": sorted(i for i in unseen_intents if c[i] > 0),
        }
        for sp, c in sorted(split_intents.items())
    }

    # 2. Per-pipeline count-matched breakdown from partA/matched.csv & partA/cells.csv
    matched_rows = list(csv.DictReader((r7 / "plot_data" / "partA" / "matched.csv").open()))
    cells_rows = list(csv.DictReader((r7 / "plot_data" / "partA" / "cells.csv").open()))

    pipe_cells = defaultdict(lambda: {"active": 0, "rescues": 0, "wer_viol": 0, "slu_viol": 0})
    for r in cells_rows:
        if r["method"] == "shared_delta_iut" and r["mic"] == "all" and r["asr"] == "whisper-medium":
            pkey = f"{r['provider']}|{r['task']}"
            if r["active"] == "True":
                pipe_cells[pkey]["active"] += 1
            if r["binding_rescue"] == "True":
                pipe_cells[pkey]["rescues"] += 1
            if r["violates_wer"] == "True":
                pipe_cells[pkey]["wer_viol"] += 1
            if r["violates_slu"] == "True":
                pipe_cells[pkey]["slu_viol"] += 1

    pipe_matched = defaultdict(lambda: {"active_cells": 0, "decisions": 0, "joint_err": 0, "matched_err": 0, "rescue_decisions": 0, "rescue_joint_err": 0, "rescue_matched_err": 0})
    for r in matched_rows:
        if r["active"] == "True" and r["asr"] == "whisper-medium":
            pkey = f"{r['provider']}|{r['task']}"
            acc = int(r["accepted_each"])
            je = int(r["joint_errors"])
            me = int(r["matched_errors"])
            pipe_matched[pkey]["active_cells"] += 1
            pipe_matched[pkey]["decisions"] += acc
            pipe_matched[pkey]["joint_err"] += je
            pipe_matched[pkey]["matched_err"] += me
            if r["binding_rescue"] == "True":
                pipe_matched[pkey]["rescue_decisions"] += acc
                pipe_matched[pkey]["rescue_joint_err"] += je
                pipe_matched[pkey]["rescue_matched_err"] += me

    pipelines = {}
    for pkey in sorted(pipe_cells.keys()):
        pm = pipe_matched[pkey]
        pc = pipe_cells[pkey]
        dec = pm["decisions"]
        j_rate = pm["joint_err"] / dec if dec else 0.0
        m_rate = pm["matched_err"] / dec if dec else 0.0
        rdec = pm["rescue_decisions"]
        rj_rate = pm["rescue_joint_err"] / rdec if rdec else 0.0
        rm_rate = pm["rescue_matched_err"] / rdec if rdec else 0.0
        pipelines[pkey] = {
            **pc,
            "decisions": dec,
            "joint_slu_err": j_rate,
            "matched_slu_err": m_rate,
            "delta_pp": (j_rate - m_rate) * 100.0,
            "rescue_decisions": rdec,
            "rescue_joint_slu_err": rj_rate,
            "rescue_matched_slu_err": rm_rate,
            "rescue_delta_pp": (rj_rate - rm_rate) * 100.0,
        }

    # Overall rescue-only count-matched vs all-active count-matched
    tot_rdec = sum(v["rescue_decisions"] for v in pipelines.values())
    tot_rje = sum(pipe_matched[k]["rescue_joint_err"] for k in pipelines)
    tot_rme = sum(pipe_matched[k]["rescue_matched_err"] for k in pipelines)
    tot_dec = sum(v["decisions"] for v in pipelines.values())
    tot_je = sum(pipe_matched[k]["joint_err"] for k in pipelines)
    tot_me = sum(pipe_matched[k]["matched_err"] for k in pipelines)

    return {
        "total_unique_intents": len(all_intents),
        "train_split_key": str(train_key),
        "train_intents_count": len(train_intents),
        "unseen_intents_count": len(unseen_intents),
        "unseen_intents": unseen_intents,
        "unseen_by_split": unseen_by_split,
        "pipelines_whisper_medium": pipelines,
        "pooled_all_43_active": {
            "decisions": tot_dec,
            "joint_err": tot_je,
            "matched_err": tot_me,
            "joint_rate": tot_je / tot_dec,
            "matched_rate": tot_me / tot_dec,
            "delta_pp": (tot_je - tot_me) / tot_dec * 100.0,
        },
        "pooled_28_rescues_only": {
            "decisions": tot_rdec,
            "joint_err": tot_rje,
            "matched_err": tot_rme,
            "joint_rate": tot_rje / tot_rdec,
            "matched_rate": tot_rme / tot_rdec,
            "delta_pp": (tot_rje - tot_rme) / tot_rdec * 100.0,
        },
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Running MC Fixed-Bet vs Kelly (R=1, R=5) + 5x 200k population audit...", flush=True)
    mc_res = run_mc_fixedbet_and_pop_audit()
    print("[2/3] Running Noisy & Full LibriSpeech matched Fixed-Bet vs Kelly...", flush=True)
    ls_res = run_librispeech_fixedbet()
    print("[3/3] Running 900-speaker overlap & SLURP per-pipeline / unseen-intent audits...", flush=True)
    spk_res = run_900spk_overlap_audit()
    slurp_res = run_slurp_pipeline_and_intents_audit()

    elapsed = round(time.time() - t0, 2)
    metrics = {
        "run_id": "run_009_p1_fixedbet_and_diagnostics",
        "elapsed_seconds": elapsed,
        "p1_4_and_p1_9_monte_carlo": mc_res,
        "p1_4_librispeech_matched": ls_res,
        "p1_5_900spk_overlap": spk_res,
        "p1_6_slurp_breakdown_and_unseen_intents": slurp_res,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    # Compact summary printed to stdout
    print(f"\n=== DONE in {elapsed:.2f}s ===")
    print("\n--- MC 5,000-trial (n=800, alpha=0.10, delta=0.05) ---")
    print("Oracle row:", mc_res["oracle_row"])
    print("First unsafe row:", mc_res["first_unsafe_row"])
    print("All 5 indep. 200k reps agree:", mc_res["all_5_independent_200k_reps_agree_on_every_grid_classification"])
    for m, st in mc_res["methods"].items():
        print(f"  {m:24s} | viol={st['pac_violation_rate']:.4f} ({st['violations']:4d}) | covW={st['mean_word_coverage']*100:5.2f}% | cWER={st['mean_pop_cwer']*100:5.2f}%")

    print("\n--- Noisy LibriSpeech (16 cells) ---")
    for m, st in ls_res["noisy_librispeech_16cells"]["summary"].items():
        print(f"  {m:24s} | act={st['active']:2d}/16 | viol={st['violations']:2d} | meanCovW={st['mean_cov_w_all_cells']*100:5.2f}%")

    print("\n--- Full LibriSpeech N_max=150 (12 cells) ---")
    for m, st in ls_res["full_librispeech_nmax150_12cells"]["summary"].items():
        print(f"  {m:24s} | act={st['active']:2d}/12 | viol={st['violations']:2d} | meanCovW={st['mean_cov_w_all_cells']*100:5.2f}%")

    print("\n--- 900-Speaker Overlap (alpha=0.05) ---")
    for k, st in spk_res.items():
        if k.startswith("alpha=0.05"):
            print(f"  {k:18s} | act={st['sc_active']:2d}/60 | aa_pass={st['aa_pass']:2d} | on_aa_pass={st['sc_active_on_aa_pass']:2d} | binding_rescues={st['sc_active_binding_rescues']:2d} | brk={st['binding_rescue_breakdown']}")

    print("\n--- SLURP Unseen Intents & Per-Pipeline ---")
    print(f"  total={slurp_res['total_unique_intents']} train={slurp_res['train_intents_count']} unseen={slurp_res['unseen_intents_count']} by_split={slurp_res['unseen_by_split']}")
    for p, st in slurp_res["pipelines_whisper_medium"].items():
        print(f"  {p:24s} | act={st['active']:2d} resc={st['rescues']:2d} viol={st['slu_viol']:2d} | allDelta={st['delta_pp']:+.2f}pp (n={st['decisions']}) | rescDelta={st['rescue_delta_pp']:+.2f}pp (n={st['rescue_decisions']})")
    print("  Pooled 43 active:", slurp_res["pooled_all_43_active"])
    print("  Pooled 28 rescues:", slurp_res["pooled_28_rescues_only"])

    # Write run_manifest.json conforming to ar_cli.py run check
    manifest = {
        "schema_version": "1.0",
        "run_id": "run_009_p1_fixedbet_and_diagnostics",
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "completed",
        "exit_code": 0,
        "command": "python3 scripts/run_fixedbet_and_diagnostics.py",
        "script": "experiments/runs/run_009_p1_fixedbet_and_diagnostics/run_p1_cpu.py",
        "seeds": [42, 9000, 9001, 9002, 9003, 9004],
        "config": {
            "device": "cpu",
            "gpu_hours": 0.0,
            "mc_trials": 5000,
            "mc_n_cal": 800,
            "mc_pop_replications": 5,
            "fixed_bet_fracs": [0.90, 0.50, 0.25],
        },
        "artifacts": {
            "metrics.json": sha256_file(metrics_path),
            "run_p1_cpu.py": sha256_file(Path(__file__).resolve()),
        },
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
