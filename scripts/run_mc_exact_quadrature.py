"""Exact quadrature population evaluation for SW-SRC Monte Carlo PAC verification (run_010).

Eliminates 200k-sample Monte Carlo oracle discretization noise by computing exact
population E[N * A_lambda] and E[D * A_lambda] via split Gauss-Legendre quadrature
over z in [0, 0.45] and [0.45, 1] combined with exact discrete summation over
(N, D_base, B, Delta_del). Replays the exact 5,000 i.i.d. trials of run_001/run_009.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
from scipy import stats
from scipy.special import comb

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proofs.verify_proofs import _sample_synthetic_asr_corpus
from src.sw_src_core import (
    build_dfit_fst_grid,
    calibrate_sw_src_betting_fst,
    calibrate_maurer_pontil,
    calibrate_hoeffding_fst,
    calibrate_studentized_fst,
    calibrate_plugin_cwer,
    calibrate_clipped_crc,
    calibrate_utterance_scrc,
)


def exact_conditional_moments_given_z(z_nodes: np.ndarray, H_max: int = 50) -> Dict[str, np.ndarray]:
    """Compute exact E[N*I(H<=H_max)|z], E[D*I(H<=H_max)|z], E[N|z], E[D|z] on z_nodes."""
    n_z = len(z_nodes)
    eN_gated = np.zeros(n_z, dtype=np.float64)
    eD_gated = np.zeros(n_z, dtype=np.float64)
    eN_ungated = np.zeros(n_z, dtype=np.float64)
    eD_ungated = np.zeros(n_z, dtype=np.float64)

    N_vals = np.arange(4, 46)  # 42 values, uniform 1/42
    B_vals = np.arange(15, 45)  # 30 values when halluc=1, uniform 1/30
    p_hal = 0.005 + 0.08 * (z_nodes > 0.45)  # shape (n_z,)

    # Precompute binomial deletion distributions for each d_base in 0..45
    del_pmf = {}
    for d in range(46):
        k = np.arange(d + 1)
        del_pmf[d] = stats.binom.pmf(k, d, 0.25)

    for N in N_vals:
        p_err = np.clip(0.01 + 0.35 * (z_nodes ** 1.4) + 0.002 * N * z_nodes, 0.005, 0.80)  # (n_z,)
        d_vals = np.arange(N + 1)  # (N+1,)
        # P(D_base = d | N, z): shape (n_z, N+1)
        binom_pmf = stats.binom.pmf(d_vals[None, :], N, p_err[:, None])

        # Case 0: no hallucination (B = 0)
        # H = max(1, N - delta) <= N <= 45 <= H_max=50 ALWAYS gated!
        # And max(N, H) = N, so D = min(d, N) = d ALWAYS!
        eD_nohal = np.sum(binom_pmf * d_vals[None, :], axis=1)  # = N * p_err
        eN_nohal_gated = np.full(n_z, float(N), dtype=np.float64)
        eD_nohal_gated = eD_nohal
        eN_nohal_ungated = eN_nohal_gated
        eD_nohal_ungated = eD_nohal

        # Case 1: hallucination (B ~ Unif{15..44})
        # For each d in 0..N, compute exact E[I(H<=H_max) | N, d, hal], E[D*I(H<=H_max) | N, d, hal], E[D | N, d, hal]
        p_gate_d = np.zeros(N + 1, dtype=np.float64)
        eD_gate_d = np.zeros(N + 1, dtype=np.float64)
        eD_ung_d = np.zeros(N + 1, dtype=np.float64)
        for d in range(N + 1):
            deltas = np.arange(d + 1)  # (d+1,)
            w_del = del_pmf[d]  # (d+1,)
            # Broadcast (30, d+1) for B and delta
            H_mat = np.maximum(1, N + B_vals[:, None] - deltas[None, :])
            D_mat = np.minimum(d + B_vals[:, None], np.maximum(N, H_mat))
            gate_mat = (H_mat <= H_max)
            # Average over B (1/30) and weight by w_del
            p_gate_d[d] = float(np.sum(gate_mat.mean(axis=0) * w_del))
            eD_gate_d[d] = float(np.sum((D_mat * gate_mat).mean(axis=0) * w_del))
            eD_ung_d[d] = float(np.sum(D_mat.mean(axis=0) * w_del))

        eN_hal_gated = N * (binom_pmf @ p_gate_d)
        eD_hal_gated = binom_pmf @ eD_gate_d
        eN_hal_ungated = np.full(n_z, float(N), dtype=np.float64)
        eD_hal_ungated = binom_pmf @ eD_ung_d

        # Combine no-hal and hal
        eN_gated += ((1.0 - p_hal) * eN_nohal_gated + p_hal * eN_hal_gated) / 42.0
        eD_gated += ((1.0 - p_hal) * eD_nohal_gated + p_hal * eD_hal_gated) / 42.0
        eN_ungated += ((1.0 - p_hal) * eN_nohal_ungated + p_hal * eN_hal_ungated) / 42.0
        eD_ungated += ((1.0 - p_hal) * eD_nohal_ungated + p_hal * eD_hal_ungated) / 42.0

    return {
        "eN_gated": eN_gated,
        "eD_gated": eD_gated,
        "eN_ungated": eN_ungated,
        "eD_ungated": eD_ungated,
    }


def build_exact_integrator(n_quad: int = 128, H_max: int = 50):
    """Split Gauss-Legendre quadrature under z=u^2 on [0, sqrt(0.45)] and [sqrt(0.45), 1] (removes sqrt(z) singularity)."""
    x, w = np.polynomial.legendre.leggauss(n_quad)
    u_split = math.sqrt(0.45)
    u1 = 0.5 * u_split * (x + 1.0)
    w1 = 0.5 * u_split * w
    u2 = u_split + 0.5 * (1.0 - u_split) * (x + 1.0)
    w2 = 0.5 * (1.0 - u_split) * w
    u_nodes = np.concatenate([u1, u2])
    u_weights = np.concatenate([w1, w2])
    z_nodes = u_nodes ** 2
    # Jacobian dz = 2*u du; Beta(1.5, 3.0) pdf = (15/4) * sqrt(z) * (1-z)^2 = (15/4) * u * (1-u^2)^2
    z_weights = u_weights * (2.0 * u_nodes) * stats.beta.pdf(z_nodes, 1.5, 3.0)

    # Verify Beta PDF integrates to 1.000000000000000
    mass = float(np.sum(z_weights))
    assert abs(mass - 1.0) < 1e-13, f"Quadrature mass error: {mass}"

    moms = exact_conditional_moments_given_z(z_nodes, H_max=H_max)
    total_E_N = float(np.sum(z_weights * moms["eN_ungated"]))
    assert abs(total_E_N - 24.5) < 1e-10, f"Expected E[N]=24.5, got {total_E_N}"

    def eval_threshold(lam: float, gated: bool = True) -> Dict[str, float]:
        if math.isinf(lam):
            return {"cwer": 0.0, "word_cov": 0.0}
        p_acc = stats.norm.cdf((-lam - z_nodes) / 0.05)
        if gated:
            acc_N = float(np.sum(z_weights * p_acc * moms["eN_gated"]))
            acc_D = float(np.sum(z_weights * p_acc * moms["eD_gated"]))
        else:
            acc_N = float(np.sum(z_weights * p_acc * moms["eN_ungated"]))
            acc_D = float(np.sum(z_weights * p_acc * moms["eD_ungated"]))
        if acc_N <= 0.0:
            return {"cwer": 0.0, "word_cov": 0.0}
        return {"cwer": acc_D / acc_N, "word_cov": acc_N / total_E_N}

    return eval_threshold, mass, total_E_N


def calibrate_fixed_bet_fst(s, D, N, H, lambda_seq, H_max, N_max, alpha, delta, frac):
    D_cap = float(max(N_max, H_max))
    a_max = alpha * float(N_max)
    b_max = D_cap
    mu0 = b_max / (b_max + a_max)
    gamma = frac / mu0
    gate = H <= H_max
    lam_hat = float("inf")
    for lam in lambda_seq:
        A = (s >= lam) & gate
        Z = np.where(A, D - alpha * N, 0.0)
        U = (b_max - Z) / (b_max + a_max)
        factors = 1.0 + gamma * (U - mu0)
        if np.any(factors <= 0.0):
            p = 1.0
        else:
            log_w = float(np.sum(np.log(factors)))
            p = min(1.0, math.exp(-log_w)) if log_w > 0.0 else 1.0
        if p <= delta:
            lam_hat = float(lam)
        else:
            break
    return {"lambda_hat": lam_hat, "H_max": H_max}


def main() -> None:
    t0 = time.time()
    out_dir = Path(__file__).resolve().parent
    alpha, delta, n_cal, n_trials, seed = 0.10, 0.05, 800, 5000, 42
    N_max = H_max = 50

    # Verify quadrature convergence between n_quad=128 and n_quad=256
    eval_128, mass128, en128 = build_exact_integrator(n_quad=128, H_max=H_max)
    eval_256, mass256, en256 = build_exact_integrator(n_quad=256, H_max=H_max)

    # Exact RNG replay of verify_theorem_3(seed=42)
    rng = np.random.default_rng(seed)
    d_fit = _sample_synthetic_asr_corpus(rng, n=1000)
    d_pop = _sample_synthetic_asr_corpus(rng, n=200000)
    lambda_seq = build_dfit_fst_grid(
        d_fit["s"], d_fit["D"], d_fit["N"], d_fit["H"],
        H_max=H_max, alpha=alpha, N_max=N_max, grid_size=30,
    )

    # Compute exact population stats + 200k pop stats for every grid point
    grid_table = []
    max_quad_diff = 0.0
    for idx, lam in enumerate(lambda_seq, start=1):
        q128 = eval_128(float(lam), gated=True)
        q256 = eval_256(float(lam), gated=True)
        max_quad_diff = max(max_quad_diff, abs(q128["cwer"] - q256["cwer"]), abs(q128["word_cov"] - q256["word_cov"]))
        A_pop = (d_pop["s"] >= lam) & (d_pop["H"] <= H_max)
        pop200_cwer = float(np.sum(d_pop["D"][A_pop]) / np.sum(d_pop["N"][A_pop]))
        pop200_cov = float(np.sum(d_pop["N"][A_pop]) / np.sum(d_pop["N"]))
        grid_table.append({
            "k": idx,
            "lambda": float(lam),
            "exact_cwer": q256["cwer"],
            "exact_word_cov": q256["word_cov"],
            "exact_safe": q256["cwer"] <= alpha,
            "pop200k_cwer": pop200_cwer,
            "pop200k_word_cov": pop200_cov,
            "pop200k_safe": pop200_cwer <= alpha,
        })

    # Find exact discrete oracle and exact continuous threshold where cWER == 0.10
    exact_safe_rows = [r for r in grid_table if r["exact_safe"]]
    exact_oracle = max(exact_safe_rows, key=lambda r: r["exact_word_cov"])
    # Bisection for continuous threshold at exact cWER = 0.10
    lo, hi = -0.8, -0.3
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if eval_256(mid, gated=True)["cwer"] <= alpha:
            hi = mid
        else:
            lo = mid
    cont_exact = eval_256(hi, gated=True)

    # Pre-cache exact pop evals for lambda_seq (both gated and ungated)
    exact_gated_map = {float(lam): eval_256(float(lam), gated=True) for lam in lambda_seq}
    exact_ungated_map = {float(lam): eval_256(float(lam), gated=False) for lam in lambda_seq}
    lam_to_k = {float(lam): idx for idx, lam in enumerate(lambda_seq, start=1)}

    def eval_choice(lam: float, gated: bool) -> Dict[str, float]:
        if math.isinf(lam):
            return {"cwer": 0.0, "word_cov": 0.0}
        m = exact_gated_map if gated else exact_ungated_map
        if lam in m:
            return m[lam]
        return eval_256(lam, gated=gated)

    # Replay EXACT 5,000 calibration trials (identical RNG sequence to verify_theorem_3!)
    method_names = [
        "SW-SRC (Betting-FST, R=1)",
        "SW-SRC (Betting-FST, R=5)",
        "Fixed-Bet (0.90/mu0)",
        "Fixed-Bet (0.50/mu0)",
        "Fixed-Bet (0.25/mu0)",
        "Maurer-Pontil + Bonferroni",
        "Maurer-Pontil + FST",
        "Hoeffding + FST",
        "Studentized Dinkelbach + FST",
        "Plug-In Empirical (ungated)",
        "Plug-In Empirical (gated)",
        "Clipped [0,1] CRC (ungated)",
        "Clipped [0,1] CRC (gated)",
        "Utterance SCRC (ungated)",
        "Utterance SCRC (gated)",
    ]
    stats_exact = {m: {"viol": 0, "cov": 0.0, "cwer": 0.0, "k_hist": {}} for m in method_names}

    for t in range(n_trials):
        cal = _sample_synthetic_asr_corpus(rng, n=n_cal)
        gate_mask = cal["H"] <= H_max
        # For gated Clipped CRC & gated Utterance SCRC, restrict to gated items via score=-inf when ungated
        s_gated = np.where(gate_mask, cal["s"], -1e9)
        res_map = {
            "SW-SRC (Betting-FST, R=1)": (
                calibrate_sw_src_betting_fst(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, n_perms=1, seed=seed + t * 37),
                True,
            ),
            "SW-SRC (Betting-FST, R=5)": (
                calibrate_sw_src_betting_fst(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, n_perms=5, seed=seed + t * 37),
                True,
            ),
            "Fixed-Bet (0.90/mu0)": (
                calibrate_fixed_bet_fst(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, 0.90),
                True,
            ),
            "Fixed-Bet (0.50/mu0)": (
                calibrate_fixed_bet_fst(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, 0.50),
                True,
            ),
            "Fixed-Bet (0.25/mu0)": (
                calibrate_fixed_bet_fst(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, 0.25),
                True,
            ),
            "Maurer-Pontil + Bonferroni": (
                calibrate_maurer_pontil(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, mode="bonferroni"),
                True,
            ),
            "Maurer-Pontil + FST": (
                calibrate_maurer_pontil(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta, mode="fst"),
                True,
            ),
            "Hoeffding + FST": (
                calibrate_hoeffding_fst(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, N_max, alpha, delta),
                True,
            ),
            "Studentized Dinkelbach + FST": (
                calibrate_studentized_fst(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, alpha, delta),
                True,
            ),
            "Plug-In Empirical (ungated)": (
                calibrate_plugin_cwer(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, alpha, use_gate=False),
                False,
            ),
            "Plug-In Empirical (gated)": (
                calibrate_plugin_cwer(cal["s"], cal["D"], cal["N"], cal["H"], lambda_seq, H_max, alpha, use_gate=True),
                True,
            ),
            "Clipped [0,1] CRC (ungated)": (
                calibrate_clipped_crc(cal["s"], cal["D"], cal["N"], lambda_seq, alpha),
                False,
            ),
            "Clipped [0,1] CRC (gated)": (
                calibrate_clipped_crc(s_gated, cal["D"], cal["N"], lambda_seq, alpha),
                True,
            ),
            "Utterance SCRC (ungated)": (
                calibrate_utterance_scrc(cal["s"], cal["D"], cal["N"], lambda_seq, alpha, delta, n_perms=1, seed=seed + t * 53),
                False,
            ),
            "Utterance SCRC (gated)": (
                calibrate_utterance_scrc(s_gated, cal["D"], cal["N"], lambda_seq, alpha, delta, n_perms=1, seed=seed + t * 53),
                True,
            ),
        }
        for m, (r, gated) in res_map.items():
            lam = float(r["lambda_hat"])
            pe = eval_choice(lam, gated=gated)
            if pe["cwer"] > alpha + 1e-12:
                stats_exact[m]["viol"] += 1
            stats_exact[m]["cov"] += pe["word_cov"]
            stats_exact[m]["cwer"] += pe["cwer"]
            k_lbl = "inf" if math.isinf(lam) else str(lam_to_k.get(lam, "ext"))
            stats_exact[m]["k_hist"][k_lbl] = stats_exact[m]["k_hist"].get(k_lbl, 0) + 1

    methods_out = {}
    for m, st in stats_exact.items():
        methods_out[m] = {
            "exact_pac_violation_rate": st["viol"] / float(n_trials),
            "exact_pac_violation_count": st["viol"],
            "exact_mean_word_cov": st["cov"] / float(n_trials),
            "exact_mean_pop_cwer": st["cwer"] / float(n_trials),
            "boundary_k_counts": {k: st["k_hist"].get(k, 0) for k in ["21", "22", "23", "24", "25", "ext", "inf"]},
        }

    elapsed = time.time() - t0
    out = {
        "run_id": "run_010_mc_exact_quadrature",
        "elapsed_seconds": round(elapsed, 2),
        "quadrature_nodes_per_interval": 256,
        "quadrature_max_diff_128_vs_256": max_quad_diff,
        "quadrature_beta_mass": mass256,
        "quadrature_E_N": en256,
        "continuous_exact_10pct": {"lambda": hi, **cont_exact},
        "exact_discrete_oracle": exact_oracle,
        "grid_boundary_k20_to_k26": [r for r in grid_table if 20 <= r["k"] <= 26],
        "full_grid": grid_table,
        "methods": methods_out,
    }
    (out_dir / "metrics.json").write_text(json.dumps(out, indent=2) + "\n")

    print(f"Done in {elapsed:.2f}s | max_quad_diff(128 vs 256)={max_quad_diff:.3e}")
    print(f"Continuous 10% exact: lam={hi:.6f}, cov={cont_exact['word_cov']*100:.3f}%, cWER={cont_exact['cwer']*100:.4f}%")
    print(f"Exact discrete oracle: k={exact_oracle['k']}, lam={exact_oracle['lambda']:.6f}, cov={exact_oracle['exact_word_cov']*100:.3f}%, cWER={exact_oracle['exact_cwer']*100:.4f}%")
    print("\nBoundary grid (k=21..25):")
    for r in grid_table:
        if 21 <= r["k"] <= 25:
            print(f"  k={r['k']:2d} lam={r['lambda']:.6f} | exact_cWER={r['exact_cwer']*100:.4f}% exact_cov={r['exact_word_cov']*100:.3f}% safe={r['exact_safe']} | pop200k_cWER={r['pop200k_cwer']*100:.4f}%")
    print("\n5,000-trial Exact Quadrature Results:")
    for m, v in methods_out.items():
        b = v["boundary_k_counts"]
        print(f"  {m:30s} | viol={v['exact_pac_violation_rate']:.4f} ({v['exact_pac_violation_count']:4d}) | cov={v['exact_mean_word_cov']*100:5.2f}% | cWER={v['exact_mean_pop_cwer']*100:5.2f}% | k22={b['22']} k23={b['23']} k24={b['24']}")


if __name__ == "__main__":
    main()
