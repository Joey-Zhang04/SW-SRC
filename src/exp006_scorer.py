"""Exp 2B. Nested fit-size ablation on the balanced LibriSpeech panel.

Run once per model, then aggregate across the complete family of contrasts.
    python -m src.exp006_scorer --run-dir DIR --model whisper-large-v3
    python -m src.exp006_scorer --run-dir DIR --aggregate

Uses utterance-level SW-SRC as in Exp 002. Test bootstraps respect speakers,
but cannot justify the independent-utterance calibration assumption. The
separate speaker-level calibration comparison belongs to Exp 2A.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .sw_src_core import (
    MatchedFeatureScorers, build_dfit_fst_grid, calibrate_sw_src_betting_fst,
    speaker_clustered_bootstrap,
)

MODELS = ("whisper-large-v3", "whisper-medium", "wav2vec2-large-960h")
ALPHAS = (0.05, 0.08, 0.10, 0.15)
SIZES = (400, 800, 1500, 3000)
BASELINES = ("u_hat", "avg_logprob", "neg_entropy")
SEED, N_MAX, B, K = 42, 150, 10_000, 10
DELTA = 0.05
CAL, TEST = slice(3000, 4500), slice(4500, 6000)


def write_json(path: Path, data):
    contents = json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(contents + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_panel(path: Path):
    raw = path.read_bytes()
    records = json.loads(raw)
    for r in records:
        r["speaker_id"] = str(r["speaker_id"]).split(":")[-1]
    ids = [r["speaker_id"] for r in records]
    if len(ids) != TEST.stop or set(Counter(ids).values()) != {K}:
        raise ValueError("Expected 600 speakers with exactly 10 utterances each")
    if len({r["utt_id"] for r in records}) != len(ids):
        raise ValueError("Duplicated utterance in mixed panel")
    order = np.random.default_rng(SEED).permutation(sorted(set(ids))).tolist()
    rank = {s: i for i, s in enumerate(order)}
    records.sort(key=lambda r: (rank[r["speaker_id"]], r["utt_id"]))
    for i in range(0, len(records), K):
        counts = Counter(r["snr_label"] for r in records[i:i + K])
        levels = {str(s).lower().replace("db", "").strip() for s in counts}
        if sorted(counts.values()) != [2, 2, 3, 3] or levels != {"clean", "15", "10", "5"}:
            raise ValueError(f"Unbalanced SNRs for {order[i // K]}: {counts}")
    X = np.array([r["features"] for r in records], dtype=float)
    D, N, H = np.array([[r[k] for k in ("D", "N", "H")] for r in records], dtype=float).T
    if X.shape != (len(ids), 11) or not np.isfinite(X).all():
        raise ValueError("Expected finite 11D features")
    if not all(np.array_equal(X[:, j], [r[k] for r in records])
               for j, k in [(0, "avg_logprob"), (3, "decoder_entropy"), (7, "H")]):
        raise ValueError("LogP, entropy or hypothesis length disagrees with feature vector")
    if not (np.all((N > 0) & (N <= N_MAX)) and np.all(H >= 0)
            and np.all((D >= abs(N - H)) & (D <= np.maximum(N, H)))):
        raise ValueError("Reference length or edit-distance bound failed")
    # Check the same utterance, condition and reference panel across backbones.
    panel = [[r["speaker_id"], r["utt_id"], r["snr_label"], r["ref_text"], r["N"]]
             for r in records]
    audit = dict(
        input_sha256=hashlib.sha256(raw).hexdigest(),
        panel_sha256=hashlib.sha256(json.dumps(panel, separators=(",", ":")).encode()).hexdigest(),
        fit_speakers_in_nested_order=order[:300], calibration_speakers=order[300:450],
        test_speakers=order[450:], observed_max_N=int(N.max()), N_outliers=int((N > N_MAX).sum()),
        test_utterance_ids=[r["utt_id"] for r in records[TEST]],
    )
    return X, D, N, H, np.repeat(order[450:], K), audit


def fit_stability(X, D, N, n, repetitions):
    """Estimate the conditional variance of predicted risks on fixed test inputs.

    Resample entire training speakers with replacement from each nested fit set.
    The test labels and calibration sample play no role in this diagnostic.
    """
    rng = np.random.default_rng(SEED + n)
    risks = np.empty((repetitions, 2, len(X[TEST])))
    for i in range(repetitions):
        draw = rng.integers(0, n // K, size=n // K)
        ix = (K * draw[:, None] + np.arange(K)).ravel()
        fitted = MatchedFeatureScorers(seed=SEED).fit(X[ix], D[ix], N[ix])
        risks[i] = [fitted.predict_rho_hat(X[TEST]), fitted.predict_u_hat(X[TEST])]
    rows = []
    for name, var in zip(("rho_hat", "u_hat"), risks.var(axis=0, ddof=1), strict=True):
        rows.append(dict(n_fit=n, scorer=name, training_bootstrap_reps=repetitions,
                         seed=SEED + n, mean_prediction_variance=float(var.mean()),
                         rms_prediction_sd=math.sqrt(float(var.mean())),
                         median_prediction_sd=float(np.median(np.sqrt(var))),
                         p95_prediction_sd=float(np.percentile(np.sqrt(var), 95))))
    return rows


def evaluate_cell(model, n, alpha, scores, D, N, H, test_speakers, h_max):
    rows, accepted = {}, {}
    for name, s in scores.items():
        grid = build_dfit_fst_grid(s[:n], D[:n], N[:n], H[:n], h_max, alpha, N_MAX, grid_size=40)
        cal = calibrate_sw_src_betting_fst(
            s[CAL], D[CAL], N[CAL], H[CAL], grid, h_max, N_MAX, alpha,
            delta=DELTA, n_perms=5, seed=SEED,
        )
        lam = cal["lambda_hat"]
        a = (s[TEST] >= lam) & (H[TEST] <= h_max)
        accepted[name] = a
        boot = speaker_clustered_bootstrap(D[TEST], N[TEST], a, test_speakers,
                                           n_boot=B, seed=SEED + 77)
        row = dict(model=model, n_fit=n, alpha=alpha, scorer=name, H_max=h_max,
                   lambda_hat=float(lam) if np.isfinite(lam) else None,
                   lambda_first=float(grid[0]), first_pvalue=cal["first_pvalue"],
                   steps_passed=cal["steps_passed"], grid_len=cal["grid_len"],
                   test_accepted_utts=int(a.sum()), test_accepted_words=int(N[TEST][a].sum()),
                   test_accepted_edits=int(D[TEST][a].sum()), test_words=int(N[TEST].sum()),
                   active=bool(a.any()), violates_alpha=bool(boot["cwer"] > alpha))
        for key in ("cwer", "word_coverage", "utt_coverage"):
            row["test_" + key] = boot[key]
            row["test_" + key + "_lo"], row["test_" + key + "_hi"] = boot[key + "_ci95"]
        rows[name] = row

    pairs = []
    rho = rows["rho_hat"]
    for base in BASELINES:
        paired = speaker_clustered_bootstrap(
            D[TEST], N[TEST], accepted["rho_hat"], test_speakers, n_boot=B,
            seed=SEED + 99, A_compare=accepted[base],
        )
        other = rows[base]
        # Use integer word counts for exact ties. Bootstrap signs include ties.
        difference = rho["test_accepted_words"] - other["test_accepted_words"]
        delta = difference / rho["test_words"]
        if not math.isclose(delta, paired["delta_word_coverage"], abs_tol=1e-14):
            raise ArithmeticError("Paired coverage difference disagrees with word counts")
        count = round(B * paired["delta_p_value_gt0"])
        low, high = paired["delta_word_coverage_ci95"]
        pairs.append(dict(
            model=model, n_fit=n, alpha=alpha, baseline=base,
            delta_words=difference, delta_wcov_pp=100 * delta,
            ci_lo_pp=100 * low, ci_hi_pp=100 * high,
            outcome="win" if difference > 0 else "loss" if difference < 0 else "tie",
            rho_active=rho["active"], baseline_active=other["active"],
            rho_word_coverage=rho["test_word_coverage"],
            baseline_word_coverage=other["test_word_coverage"],
            rho_cwer=rho["test_cwer"], baseline_cwer=other["test_cwer"],
            rho_violates=rho["violates_alpha"], baseline_violates=other["violates_alpha"],
            n_boot_le_zero=count, p_raw_one_sided=count / B, p_plus1=(count + 1) / (B + 1),
        ))
    return list(rows.values()), pairs


def adjust_holm(pairs, family):
    """Holm over all planned tests, retaining inactive cells and ties."""
    running = 0.0
    for j, p in enumerate(sorted(pairs, key=lambda x: x["p_plus1"])):
        running = min(1.0, max(running, (len(pairs) - j) * p["p_plus1"]))
        p["p_holm_" + family] = running
        p["significant_" + family] = running <= DELTA


def summarize(pairs, family):
    out = []
    for n in SIZES:
        for base in BASELINES:
            cmp = [p for p in pairs if p["n_fit"] == n and p["baseline"] == base]
            freq = Counter(p["outcome"] for p in cmp)
            out.append(dict(
                n_fit=n, baseline=base, tests=len(cmp), wins=freq["win"], ties=freq["tie"],
                losses=freq["loss"], both_abstain=sum(not p["rho_active"] and not p["baseline_active"]
                                                     for p in cmp),
                rho_violations=sum(p["rho_violates"] for p in cmp),
                baseline_violations=sum(p["baseline_violates"] for p in cmp),
                mean_delta_pp=float(np.mean([p["delta_wcov_pp"] for p in cmp])),
                significant=sum(p["significant_" + family] for p in cmp),
                significant_without_rho_violation=sum(
                    p["significant_" + family] and not p["rho_violates"] for p in cmp),
            ))
    return out


def run(root, model, refits):
    out = root / "2B" / model
    out.mkdir(parents=True, exist_ok=True)
    X, D, N, H, speakers, audit = load_panel(root / "predictions" / model / "mixed.json")
    # Keep the gate fixed across all sizes without borrowing extra fit examples.
    h_max = min(N_MAX, math.ceil(float(np.percentile(H[:SIZES[0]], 98.5))))
    protocol = dict(
        panel="mixed", seed=SEED, nested_fit_utterances=SIZES, calibration_utterances=1500,
        test_utterances=1500, alphas=ALPHAS, delta=DELTA, R=5, N_max=N_MAX, H_max=h_max,
        H_max_source="Ceiling of 98.5th percentile of H on the first 400 fit utterances, capped at 150",
        grid="Core fit-only grid rebuilt per scorer, size and alpha, grid_size=40",
        calibration="Utterance-level SW-SRC. Repeated speakers limit iid interpretation.",
        bootstrap="Fixed-rule percentile test-speaker bootstrap, 95% intervals",
        bootstrap_reps=B, marginal_seed=SEED + 77, paired_seed=SEED + 99,
        empty_set="ASM-001 gives zero cWER. Use active=false to identify abstentions.",
        contrast="100 * (rho word coverage - baseline word coverage), in percentage points",
        alternative="Delta > 0. One-sided (1 + count[delta_boot <= 0]) / (B + 1)",
        refits=refits, refit_method="Resample fit speakers within size. Variance across predicted risks on fixed test inputs.",
    )
    rows, pairs, stability = [], [], []
    test_scores = [
        dict(utt_id=uid, speaker_id=str(speaker), D=int(d), N=int(n), H=int(h),
             avg_logprob=float(x[0]), neg_entropy=float(-x[3]))
        for uid, speaker, d, n, h, x in zip(
            audit["test_utterance_ids"], speakers, D[TEST], N[TEST], H[TEST], X[TEST], strict=True)
    ]
    for n in SIZES:
        fitted = MatchedFeatureScorers(seed=SEED).fit(X[:n], D[:n], N[:n])
        scores = dict(rho_hat=fitted.score_rho(X), u_hat=fitted.score_u(X),
                      avg_logprob=X[:, 0], neg_entropy=-X[:, 3])
        for name in ("rho_hat", "u_hat"):
            for row, score in zip(test_scores, scores[name][TEST], strict=True):
                row[f"{name}_{n}"] = float(score)
        for alpha in ALPHAS:
            results, comparisons = evaluate_cell(model, n, alpha, scores, D, N, H, speakers, h_max)
            rows.extend(results)
            pairs.extend(comparisons)
        if refits:
            stability.extend(fit_stability(X, D, N, n, refits))
        print(f"{model} n_fit={n} complete", flush=True)
    adjust_holm(pairs, "model")
    summary = summarize(pairs, "model")
    write_csv(out / "metrics.csv", rows)
    write_csv(out / "contrasts.csv", pairs)
    write_json(out / "test_scores.json", test_scores)
    write_json(out / "summary.json", dict(
        model=model, protocol=protocol, split=audit, metrics=rows, contrasts=pairs,
        holm_model_m=len(pairs), by_size_and_baseline=summary, fit_stability=stability,
    ))


def check_saved_rules(root, result):
    """Reconstruct the test counts from exported scores and frozen rules."""
    model = result["model"]
    path = root / "predictions" / model / "mixed.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != result["split"]["input_sha256"]:
        raise ValueError(f"{model}: cached predictions changed after fitting")
    scores = json.loads((root / "2B" / model / "test_scores.json").read_text())
    if [s["utt_id"] for s in scores] != result["split"]["test_utterance_ids"]:
        raise ValueError(f"{model}: test IDs and scores differ")
    for row in result["metrics"]:
        name = row["scorer"]
        if name in ("rho_hat", "u_hat"):
            name += f"_{row['n_fit']}"
        lam = row["lambda_hat"]
        keep = [s for s in scores if lam is not None and s[name] >= lam and s["H"] <= row["H_max"]]
        if (len(keep) != row["test_accepted_utts"]
                or sum(s["N"] for s in keep) != row["test_accepted_words"]
                or sum(s["D"] for s in keep) != row["test_accepted_edits"]):
            raise ValueError(f"{model}: test counts disagree for {name}, alpha={row['alpha']}")


def aggregate(root):
    out = root / "2B"
    runs = [json.loads((out / m / "summary.json").read_text()) for m in MODELS]
    if len({r["split"]["panel_sha256"] for r in runs}) != 1:
        raise ValueError("Backbones were evaluated on different panels")
    if any(r["model"] != m or len(r["metrics"]) != 64 or len(r["contrasts"]) != 48
           for m, r in zip(MODELS, runs, strict=True)):
        raise ValueError("Incomplete model outputs")
    if len({r["protocol"]["refits"] for r in runs}) != 1:
        raise ValueError("Inconsistent training-bootstrap counts")
    for r in runs:
        check_saved_rules(root, r)
    pairs = [p for r in runs for p in r["contrasts"]]
    rows = [p for r in runs for p in r["metrics"]]
    stability = [dict(model=r["model"], **v) for r in runs for v in r["fit_stability"]]
    adjust_holm(pairs, "all")
    write_csv(out / "contrasts.csv", pairs)
    write_csv(out / "metrics.csv", rows)
    write_json(out / "summary.json", dict(
        models=MODELS, holm_all_m=len(pairs), holm_model_m=48, rules_reconstructed=len(rows),
        primary_family="All 144 planned contrasts including abstentions. Within-model Holm is secondary.",
        panel_sha256=runs[0]["split"]["panel_sha256"], fit_stability=stability,
        by_size_and_baseline=summarize(pairs, "all"),
        significant=[p for p in pairs if p["significant_all"]],
        active_rules=sum(r["active"] for r in rows), violations=sum(r["violates_alpha"] for r in rows),
    ))
    print(f"2B: {len(rows)} rules, {len(pairs)} contrasts, {sum(p['significant_all'] for p in pairs)} Holm rejections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=MODELS)
    mode.add_argument("--aggregate", action="store_true")
    parser.add_argument("--refits", type=int, default=20, help="Training-speaker bootstrap reps, or 0")
    args = parser.parse_args()
    if args.refits < 0 or args.refits == 1:
        parser.error("Use 0 or at least two training refits")
    if args.aggregate:
        aggregate(args.run_dir)
    else:
        run(args.run_dir, args.model, args.refits)
