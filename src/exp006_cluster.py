"""Exp 2A. Run via python -m src.exp006_cluster --run-dir ROOT --model SLUG.

The inferential unit for the four primary methods is a whole speaker. Selection
still acts on utterances. The target is the ratio of expected accepted cluster
totals, estimated by the ratio of test totals. Independent and identically
distributed speakers and the population length bound are assumptions.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from src import sw_src_core as core


ALPHAS = (0.05, 0.08, 0.10, 0.15)
N_MAX, DELTA, K, SEED = 150, 0.05, 10, 42
G_FIT, G_TEST = 100, 150
SEEDS = tuple(range(42, 52))
BET = "Speaker-Cluster Betting-FST"
MP = "Speaker-Cluster Maurer-Pontil + FST"
HOEFF = "Speaker-Cluster Hoeffding + FST"
STUD = "Speaker-Cluster Studentized + FST"


def read_panel(path):
    records = json.loads(path.read_text())
    speakers = defaultdict(list)
    counts = defaultdict(Counter)
    seen = {}
    for i, row in enumerate(records):
        person = str(row["speaker_id"]).split(":")[-1]
        speakers[person].append(i)
        counts[person][row["snr_label"]] += 1
        seen[row["utt_id"]] = (person, row["ref_text"], row["N"])
    if len(seen) != len(records) or not records:
        raise ValueError(f"{path}: empty panel or duplicated utterance IDs")
    for person, ix in speakers.items():
        ix.sort(key=lambda j: records[j]["utt_id"])
        if len(ix) != K:
            raise ValueError(f"{path}: speaker {person} has {len(ix)} utterances, expected {K}")
        levels = counts[person]
        if path.stem == "clean":
            if set(levels) != {"clean"}:
                raise ValueError(f"{path}: unexpected levels {levels}")
        else:
            names = {str(x).lower().replace("db", "").strip() for x in levels}
            if sorted(levels.values()) != [2, 2, 3, 3] or names != {"clean", "15", "10", "5"}:
                raise ValueError(f"{path}: unbalanced speaker {person}, levels {levels}")
    x = np.array([r["features"] for r in records], dtype=float)
    d, n, h = (np.array([r[key] for r in records], dtype=float) for key in ("D", "N", "H"))
    if x.shape != (len(records), 11) or not np.isfinite(x).all():
        raise ValueError(f"{path}: invalid features")
    for i, key in ((0, "avg_logprob"), (3, "decoder_entropy"), (7, "H")):
        if not np.array_equal(x[:, i], [r[key] for r in records]):
            raise ValueError(f"{path}: inconsistent {key} in feature vector")
    if not ((n > 0) & (n <= N_MAX) & (h >= 0) & (d >= abs(n - h)) & (d <= np.maximum(n, h))).all():
        raise ValueError(f"{path}: invalid lengths or outliers (N_max observed {n.max()})")
    return speakers, seen, x, d, n, h


def ceilings(n, alpha):
    """The length-aware upper bound is a diagnostic, never part of calibration.

    At each step D>=0 and A<=1 imply Z_g>=-alpha*sum_i N_gi. Drop the three
    smallest possible upper factors to maximize over the warmup positions.
    """
    words = n.reshape(-1, K).sum(axis=1)
    g = len(words)
    return dict(
        minimum_possible_g=3 + math.ceil(math.log(1 / DELTA) / math.log1p(0.9 * alpha)),
        wealth_ceiling=(1 + 0.9 * alpha) ** (g - 3),
        mean_N_cal=float(n.mean()),
        length_ceiling=float(np.prod(1 + 0.9 * alpha * np.sort(words)[3:] / (K * N_MAX))),
        rejection_wealth=1 / DELTA,
    )


def cluster_fst(s, d, n, h, grid, h_max, alpha):
    """Exact cluster totals and FST stopping. One Z_g observation per speaker.

    Vectorize the MP, Hoeffding and t bounds from sw_src_core over thresholds.
    Preserve the core's per-utterance subtraction, summation and permutation seeds.
    """
    g = len(s) // K
    grid = np.asarray(grid, dtype=float)
    a, b = alpha * (N_MAX * K), float(max(N_MAX, h_max) * K)
    gate = (s >= grid[:, None]) & (h <= h_max)
    z = ((d - alpha * n) * gate).reshape(len(grid), g, K).sum(axis=2)
    mean, var = z.mean(axis=1), z.var(axis=1, ddof=1)
    lmp = math.log(2 / DELTA)
    mp = np.sqrt(2 * var * lmp / g) + 7 * (a + b) * lmp / (3 * (g - 1))
    hoeff = (a + b) * math.sqrt(math.log(1 / DELTA) / (2 * g))
    stud = stats.t.ppf(1 - DELTA, df=g - 1) * np.sqrt(var) / math.sqrt(g)
    passes = {
        MP: mean + mp <= 0, HOEFF: mean + hoeff <= 0,
        STUD: np.where(var == 0, mean < 0, mean + stud <= 0),
    }
    diag = ceilings(n, alpha)
    pvals = []
    for i, row in enumerate(z):
        p, e = core.betting_pvalue(row, a, b, n_perms=5, seed=SEED + 1000 + i)
        if e > diag["length_ceiling"] * (1 + 1e-10):
            raise AssertionError("Length-specific wealth bound exceeded")
        if i == 0:
            diag.update(first_pvalue=p, first_evalue=e, first_cal_accepted=int(gate[0].sum()),
                        first_cal_cwer=core.compute_corpus_metrics(d, n, gate[0])["cwer"])
        pvals.append(p)
        if p > DELTA:
            break
    passes[BET] = np.asarray(pvals) <= DELTA
    out = []
    for name, ok in passes.items():
        k = int(np.cumprod(ok).sum())
        out.append(dict(method=name, lambda_hat=float(grid[k - 1]) if k else math.inf,
                        H_max=h_max, steps_passed=k, **(diag if name == BET else {})))
    return out


def alternatives(s, d, n, h, grid, h_max, alpha):
    """Run 004 utterance baselines for comparison and a speaker-unit CRC.

    The latter uses G calibration observations of the mean clipped loss in
    each K-utterance cluster. Neither CRC targets conditional corpus WER.
    """
    args = (s, d, n, h, grid, h_max)
    values = [
        core.calibrate_sw_src_betting_fst(*args, N_MAX, alpha, DELTA, n_perms=5, seed=SEED),
        core.calibrate_maurer_pontil(*args, N_MAX, alpha, DELTA, mode="fst"),
        core.calibrate_hoeffding_fst(*args, N_MAX, alpha, DELTA),
        core.calibrate_studentized_fst(*args, alpha, DELTA),
        core.calibrate_plugin_cwer(*args, alpha, use_gate=False),
        core.calibrate_clipped_crc(s, d, n, grid, alpha),
    ]
    g = len(n) // K
    candidates = np.sort(np.unique(np.r_[grid, s.min() - 1e-6]))[::-1]
    losses = np.minimum(d / n, 1) * (s >= candidates[:, None])
    clipped = losses.reshape(len(candidates), g, K).mean(axis=2)
    ok = (clipped.sum(axis=1) + 1) / (g + 1) <= alpha
    values.append(dict(method="Speaker-Cluster Clipped [0,1] CRC",
                       lambda_hat=float(candidates[ok][-1]) if ok.any() else math.inf, H_max=10**9))
    values.append(dict(method="Accept All", lambda_hat=-math.inf, H_max=10**9))
    return values


def evaluate(panel, model, data, orders, sizes):
    speakers, _, x, d, n, h = data
    rows, fits = [], []
    for seed, order in orders.items():
        ix = np.array([speakers[p] for p in order])
        fit, cal, test = ix[:G_FIT].ravel(), ix[G_FIT:-G_TEST].ravel(), ix[-G_TEST:].ravel()
        model_fit = core.MatchedFeatureScorers(seed=SEED).fit(x[fit], d[fit], n[fit])
        scores = model_fit.score_rho(x)
        h_max = min(N_MAX, math.ceil(np.percentile(h[fit], 98.5)))
        test_ids = np.repeat(order[-G_TEST:], K)
        bootstrap_cache = {}
        for alpha in ALPHAS:
            grid = core.build_dfit_fst_grid(scores[fit], d[fit], n[fit], h[fit],
                                            h_max, alpha, N_MAX, grid_size=40)
            config = dict(panel=panel, model=model, split_seed=seed, alpha=alpha)
            fits.append(dict(**config, h_max=h_max, grid=grid.tolist()))
            for g in sizes:
                c = cal[:g*K]
                args = (scores[c], d[c], n[c], h[c], grid, h_max, alpha)
                methods = cluster_fst(*args) + alternatives(*args)
                if seed == SEED:
                    reference = core.calibrate_cluster_betting_fst(
                        *args[:4], np.repeat(order[G_FIT:G_FIT+g], K), grid,
                        h_max, N_MAX, K, alpha, DELTA, n_perms=5, seed=SEED)
                    bet = next(o for o in methods if o["method"] == BET)
                    if reference["lambda_hat"] != bet["lambda_hat"] or reference["steps_passed"] != bet["steps_passed"]:
                        raise AssertionError("Failed direct cluster betting parity check")
                for result in methods:
                    lam = result.pop("lambda_hat")
                    gate = result.pop("H_max")
                    accept = (scores[test] >= lam) & (h[test] <= gate)
                    mt = core.compute_corpus_metrics(d[test], n[test], accept)
                    if seed == SEED:
                        key = accept.tobytes()
                        if key not in bootstrap_cache:
                            ci = core.speaker_clustered_bootstrap(
                                d[test], n[test], accept, test_ids, n_boot=1000, seed=SEED)
                            bootstrap_cache[key] = {k: v for k, v in ci.items() if k.endswith("_ci95")}
                        mt.update(bootstrap_cache[key])
                    rows.append(dict(
                        **config, g_cal=g, **result, **mt, h_max=gate if gate <= N_MAX else None,
                        lambda_hat=lam if math.isfinite(lam) else None,
                        test_speakers_accepted=int(accept.reshape(-1, K).any(axis=1).sum()),
                        accepted_edits=int(d[test][accept].sum()), active=bool(accept.any()),
                        violated=mt["cwer"] > alpha, selected=lam < math.inf,
                        max_N_cal=int(n[c].max()), max_N_test=int(n[test].max()),
                    ))
    return rows, fits


def summarize(rows):
    groups = defaultdict(list)
    by = ("panel", "model", "alpha", "g_cal", "method")
    for row in rows:
        groups[tuple(row[k] for k in by)].append(row)
    summary = []
    for values, group in groups.items():
        active = [r for r in group if r["active"]]
        fields = dict(zip(by, values))
        fields.update(n_splits=len(group), n_selected=sum(r["selected"] for r in group),
                      n_active=len(active), n_violations=sum(r["violated"] for r in group),
                      violation_rate=sum(r["violated"] for r in group) / len(group),
                      violation_rate_active=sum(r["violated"] for r in active) / len(active) if active else None)
        for key, selected in (("word_coverage", group), ("utt_coverage", group), ("cwer", active)):
            x = [r[key] for r in selected]
            fields[key + "_mean"] = float(np.mean(x)) if x else None
            fields[key + "_sd"] = float(np.std(x, ddof=1)) if len(x) > 1 else None
            fields[key + "_min"] = min(x, default=None)
            fields[key + "_max"] = max(x, default=None)
        summary.append(fields)
    return summary


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    dest = args.run_dir / "2A" / args.model
    dest.mkdir(exist_ok=True, parents=True)
    folder = args.run_dir / "predictions" / args.model
    data = {panel: read_panel(folder / f"{panel}.json") for panel in ("clean", "mixed")}
    if data["clean"][1] != data["mixed"][1]:
        raise ValueError("Clean and mixed panels must pair by utterance ID, speaker and reference")
    people = sorted(data["clean"][0])
    max_g = len(people) - G_FIT - G_TEST
    if max_g < 150:
        raise ValueError("Insufficient speakers")
    sizes = [g for g in (50, 71, 72, 100, 150, 200, 300) if g < max_g] + [max_g]
    orders = {seed: np.random.default_rng(seed).permutation(people).tolist() for seed in SEEDS}
    save(dest / "splits.json", {seed: dict(fit=seq[:G_FIT], cal=seq[G_FIT:-G_TEST], test=seq[-G_TEST:])
                                for seed, seq in orders.items()})
    rows, fits = [], []
    for panel, subset in data.items():
        group, grids = evaluate(panel, args.model, subset, orders, sizes)
        rows.extend(group)
        fits.extend(grids)
    save(dest / "grids.json", fits)
    save(dest / "multi_split.json", rows)
    save(dest / "primary.json", [r for r in rows if r["split_seed"] == SEED])
    save(dest / "summary.json", summarize(rows))
    save(dest / "protocol.json", dict(
        model=args.model, g_fit=G_FIT, g_test=G_TEST, g_cal_nested=sizes, split_seeds=SEEDS,
        primary_seed=SEED, model_and_permutation_seed=SEED, K_spk=K, N_max=N_MAX,
        max_N=int(data["clean"][4].max()), n_above_cap=0, delta=DELTA,
        alphas=ALPHAS, warmup=3, bet_cap_fraction=0.9, permutations=5,
        h_max_rule="min(150, ceil(fit H percentile 98.5))", primary_bootstrap_draws=1000,
        cluster_fst=[BET, MP, HOEFF, STUD], cluster_bet_core_parity_checked_on_primary=True,
        wealth_ceiling_at_58_alpha005=(1 + 0.9 * 0.05)**55,
        interpretation=[
            "Selections act on utterances. Speaker tests use totals within each fixed-size speaker.",
            "Finite-sample control for cluster betting, MP and Hoeffding assumes iid bounded speaker clusters.",
            "Disjointness and observed lengths are checked. They cannot establish population assumptions.",
            "The length ceiling removes the three smallest upper factors for warmup. It never affects selections.",
            "Studentized is asymptotic. Clipped CRC targets unconditional clipped loss. Plug-in is descriptive.",
            "Unprefixed utterance tests are sensitivity analyses under within-speaker dependence.",
            "Null thresholds mean abstention, except for Accept All. Null h_max denotes no gate.",
            "Raw cWER uses zero on empty selections. Summary cWER excludes those cells. Coverage includes them.",
            "Violations refer to empirical test cWER > alpha. Splits overlap and are not independent trials.",
            "Primary 95% percentile intervals resample test speakers with the fitted rule fixed.",
        ]))
    print(f"{args.model} 2A: {len(rows)} cells, {len(people)} speakers, {len(SEEDS)} splits, cap check passed")


if __name__ == "__main__":
    main()
