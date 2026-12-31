"""EXP-001: Exact Rational, LP, and 5,000-Trial PAC Monte Carlo Theorem Verification.

Outputs:
- experiments/runs/run_001_theorem_verification/metrics.json
- experiments/runs/run_001_theorem_verification/plot_data/mc_pac_comparison.csv
- experiments/runs/run_001_theorem_verification/plot_data/sharp_null_audit.csv
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proofs.verify_proofs import verify_proposition_1, verify_theorem_2, verify_theorem_3


def main() -> None:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.time()

    run_dir = ROOT / "experiments" / "runs" / "run_001_theorem_verification"
    plot_dir = run_dir / "plot_data"
    plot_dir.mkdir(parents=True, exist_ok=True)

    p1 = verify_proposition_1()
    p2 = verify_theorem_2(seed=42)
    p3 = verify_theorem_3(n_trials=5000, n_cal=800, alpha=0.10, delta=0.05, seed=42)

    # Also run n_cal power scaling sweep (n_cal in {200, 400, 800, 1200, 2000}) with 1,000 trials each
    # for a clean plot of Betting-FST vs Maurer-Pontil + Bonferroni / FST vs Hoeffding vs Studentized!
    scaling_rows = []
    for n_cal in [200, 400, 800, 1200, 2000]:
        sub = verify_theorem_3(n_trials=1000, n_cal=n_cal, alpha=0.10, delta=0.05, seed=100 + n_cal)
        for m_name, stats_dict in sub["methods"].items():
            scaling_rows.append({
                "n_cal": n_cal,
                "method": m_name,
                "pac_violation_rate": stats_dict["pac_violation_rate"],
                "mean_word_coverage": stats_dict["mean_word_coverage"],
                "mean_pop_cwer": stats_dict["mean_pop_cwer"],
                "oracle_word_coverage": sub["oracle_word_coverage"],
            })

    # Write decoupled plot_data CSVs
    with open(plot_dir / "mc_pac_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["method", "pac_violation_rate", "mean_word_coverage", "mean_pop_cwer", "oracle_word_coverage"],
        )
        writer.writeheader()
        for m_name, st in p3["methods"].items():
            writer.writerow({
                "method": m_name,
                "pac_violation_rate": f"{st['pac_violation_rate']:.6f}",
                "mean_word_coverage": f"{st['mean_word_coverage']:.6f}",
                "mean_pop_cwer": f"{st['mean_pop_cwer']:.6f}",
                "oracle_word_coverage": f"{p3['oracle_word_coverage']:.6f}",
            })

    with open(plot_dir / "mc_ncal_scaling.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["n_cal", "method", "pac_violation_rate", "mean_word_coverage", "mean_pop_cwer", "oracle_word_coverage"],
        )
        writer.writeheader()
        for row in scaling_rows:
            writer.writerow({
                "n_cal": row["n_cal"],
                "method": row["method"],
                "pac_violation_rate": f"{row['pac_violation_rate']:.6f}",
                "mean_word_coverage": f"{row['mean_word_coverage']:.6f}",
                "mean_pop_cwer": f"{row['mean_pop_cwer']:.6f}",
                "oracle_word_coverage": f"{row['oracle_word_coverage']:.6f}",
            })

    with open(plot_dir / "sharp_null_audit.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["test", "empirical_type1_rate", "nominal_delta", "n_trials"])
        writer.writeheader()
        sba = p3["sharp_boundary_null_audit"]
        writer.writerow({"test": "Betting-Martingale (SW-SRC)", "empirical_type1_rate": f"{sba['betting_type1_rate']:.6f}", "nominal_delta": "0.05", "n_trials": "5000"})
        writer.writerow({"test": "Studentized Dinkelbach (Asymp.)", "empirical_type1_rate": f"{sba['studentized_asymptotic_type1_rate']:.6f}", "nominal_delta": "0.05", "n_trials": "5000"})
        writer.writerow({"test": "Clopper-Pearson SLU", "empirical_type1_rate": f"{sba['clopper_pearson_slu_type1_rate']:.6f}", "nominal_delta": "0.05", "n_trials": "5000"})

    elapsed = time.time() - t0
    metrics = {
        "run_id": "run_001_theorem_verification",
        "elapsed_seconds": round(elapsed, 2),
        "proposition_1": p1,
        "theorem_2": p2,
        "theorem_3_5000_trials": p3,
        "ncal_scaling_1000_trials": scaling_rows,
    }
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"EXP-001 completed in {elapsed:.2f}s. Saved to {run_dir}")
    print("Theorem 3 (5,000 trials, n_cal=800, alpha=0.10, delta=0.05):")
    for m_name, st in p3["methods"].items():
        print(f"  {m_name:32s} | viol={st['pac_violation_rate']:.4f} | wcov={st['mean_word_coverage']:.4f} | cWER={st['mean_pop_cwer']:.4f}")
    print("Sharp Boundary Null Audit (5,000 trials):", p3["sharp_boundary_null_audit"])


if __name__ == "__main__":
    main()
