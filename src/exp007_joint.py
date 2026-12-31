"""Run 007 Part A, strictly offline. Run from project root using the project's .venv.

python -m src.exp007_joint --asr A.jsonl --model A --out out/A [--llm name=pred.jsonl ...]
python -m src.exp007_joint --combine out/A out/B --out out/pooled

Cells are ASR x SLU system x task x two target levels. Tables count each cell
once. Pooled rates sum the underlying counts (so a test utterance may count
once per active cell). Bootstrap resamples a speaker/source jointly across
every cell of a panel. All selection masks stay fixed for that diagnostic.
"""
import argparse
import csv
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from src.exp006_slu import choose_weight, save
from src.sw_src_core import (
    FEATURE_NAMES, MatchedFeatureScorers, build_dfit_fst_grid, calibrate_clipped_crc,
    calibrate_hoeffding_fst, calibrate_maurer_pontil, calibrate_plugin_cwer,
    calibrate_sgr_clopper_pearson, calibrate_studentized_fst, calibrate_sw_src_betting_fst,
)

SEED, DELTA, R, BOOT = 42, .05, 5, 2000
WER = (.10, .15, .20, .25)
SLU = (.05, .10, .15, .20)
FOLDS = ("slu_train", "fit", "cal", "test")
SHARED = "shared_delta_iut"
KEYS = ("asr", "provider", "task", "alpha_wer", "alpha_slu")
DEVICES = ("all", "headset", "distant")
COUNTS = ("m_total", "n_total", "m_acc", "n_acc", "d_acc", "k_err")


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return a / b if b else None


def rates(c):
    return dict(**c, utt_coverage=ratio(c["m_acc"], c["m_total"]),
                word_coverage=ratio(c["n_acc"], c["n_total"]),
                cwer=ratio(c["d_acc"], c["n_acc"]), slu_err=ratio(c["k_err"], c["m_acc"]))


def metrics(d, n, err, accepted, group):
    take = accepted & group
    return rates(dict(m_total=int(group.sum()), n_total=int(n[group].sum()),
                      m_acc=int(take.sum()), n_acc=int(n[take].sum()),
                      d_acc=int(d[take].sum()), k_err=int(err[take].sum())))


def pooled(rows, device):
    return rates({k: sum(r["test"][device][k] for r in rows) for k in COUNTS})


def summarize(rows):
    active = [r for r in rows if r["active"]]
    return dict(
        cells=len(rows), reject_all=sum(r["reject_all"] for r in rows),
        active=len(active), violations_wer=sum(r["violates_wer"] for r in active),
        violations_slu=sum(r["violates_slu"] for r in active),
        violations_either=sum(r["violates_either"] for r in active),
        accept_all_violations=sum(r["accept_all_violates"] for r in rows),
        binding_rescues=sum(r["binding_rescue"] for r in rows),
        mean_active_utt_coverage=ratio(sum(r["test"]["all"]["utt_coverage"] for r in active), len(active)),
        mean_active_slu_err=ratio(sum(r["test"]["all"]["slu_err"] for r in active), len(active)),
        active_pooled={g: pooled(active, g) for g in DEVICES},
        all_cells_pooled={g: pooled(rows, g) for g in DEVICES},
    )


def paired(counts):
    """Row per test cluster, columns accepted, errors for joint then matched."""
    j, ej, m, em = map(int, counts.sum(axis=0))
    if j != m:
        raise AssertionError("Unmatched acceptance counts")
    result = dict(accepted_each=j, joint_errors=ej, matched_errors=em,
                  joint_slu_err=ratio(ej, j), matched_slu_err=ratio(em, m),
                  diff=ratio(ej-em, j), ci95_lo=None, ci95_hi=None,
                  p_two_sided=None, n_valid_boot=0, n_clusters=len(counts))
    if not j or len(counts) < 2:
        return result
    rng = np.random.default_rng(SEED)
    # Shared bootstrap indices preserve dependence from repeated test items.
    pieces = []
    for start in range(0, BOOT, 100):
        ids = rng.integers(0, len(counts), size=(min(100, BOOT-start), len(counts)))
        a, b, c, e = counts[ids].sum(axis=1).T
        ok = (a > 0) & (c > 0)
        pieces.append(b[ok] / a[ok] - e[ok] / c[ok])
    diffs = np.concatenate(pieces)
    if len(diffs):
        tails = min(np.count_nonzero(diffs <= 0), np.count_nonzero(diffs >= 0))
        lo, hi = np.quantile(diffs, [.025, .975])
        result.update(ci95_lo=float(lo), ci95_hi=float(hi),
                      p_two_sided=min(1., 2 * (1 + tails) / (1 + len(diffs))),
                      n_valid_boot=len(diffs))
    return result


def asr_policies(asr, d, n, h, fit, cal, hmax, nmax, aw):
    grid = build_dfit_fst_grid(asr[fit], d[fit], n[fit], h[fit], hmax, aw, nmax, grid_size=40)
    x = (asr[cal], d[cal], n[cal], h[cal], grid, hmax)
    policies = dict(
        asr_only=calibrate_sw_src_betting_fst(*x, nmax, aw, DELTA, n_perms=R, seed=SEED),
        maurer_pontil_fst=calibrate_maurer_pontil(*x, nmax, aw, DELTA, mode="fst"),
        hoeffding_fst=calibrate_hoeffding_fst(*x, nmax, aw, DELTA),
        studentized_fst=calibrate_studentized_fst(*x, aw, DELTA),
        plugin=calibrate_plugin_cwer(*x, aw, use_gate=False),
        clipped_crc=calibrate_clipped_crc(asr[cal], d[cal], n[cal], grid, aw),
        accept_all=dict(method="Accept All", lambda_hat=-1e18, H_max=10**9),
    )
    return grid, policies


def split_checks(records, folds):
    if sum(map(len, folds.values())) != len(records) or not all(map(len, folds.values())):
        raise ValueError("Each row must belong to exactly one of four nonempty folds")
    if len({r["utt_id"] for r in records}) != len(records):
        raise ValueError("Duplicate recording identifier")
    by_fold, overlap = {}, {}
    for field in ("slurp_id", "speaker_id"):
        if any(r.get(field) is None or str(r[field]).strip().lower() in
               {"", "nan", "none", "null", "unknown", "-1"} for r in records):
            if field == "slurp_id":
                raise ValueError("Each row requires a source id")
            overlap[field] = None
            continue
        by_fold[field] = {f: {str(records[i][field]) for i in idx} for f, idx in folds.items()}
        seen = Counter(value for ids in by_fold[field].values() for value in ids)
        overlap[field] = sum(v > 1 for v in seen.values())
    if overlap["slurp_id"]:
        raise ValueError("Same SLURP source across folds")
    unit = "speaker_id" if "speaker_id" in by_fold else "slurp_id"
    return unit, dict(overlapping_ids=overlap, distinct_by_fold={
        field: {k: len(v) for k, v in counts.items()} for field, counts in by_fold.items()})


def predict(records, folds, providers):
    from src.run_exp003_minds14_slu import build_slu_pipeline

    train = folds["slu_train"]
    texts = [r.get("slu_text", r["hyp_text"]) for r in records]
    labels = {task: np.asarray([r[task] for r in records]) for task in ("intent", "scenario")}
    for task, y in labels.items():
        clf = build_slu_pipeline().fit([texts[i] for i in train], y[train])
        probs = clf.predict_proba(texts)
        yield "TFIDF", task, y, clf.classes_[probs.argmax(axis=1)], probs.max(axis=1)
    seen = {"TFIDF"}
    for spec in providers:
        provider, path = spec.split("=", 1)
        if not provider or provider in seen:
            raise ValueError("Empty or duplicate provider")
        seen.add(provider)
        rows = read_rows(path)
        index = {str(r["utt_id"]): r for r in rows}
        required = {str(r["utt_id"]) for r in records if r["fold"] != "slu_train"}
        if len(rows) != len(index) or set(index) != required:
            raise ValueError(f"{provider} must contain exactly one row per fit/cal/test item")
        allowed = set(labels["scenario"])
        pred, confidence = [], []
        for r in records:
            if r["fold"] == "slu_train":
                pred.append("")
                confidence.append(np.nan)
                continue
            p = index[str(r["utt_id"])]
            if p["scenario"] not in allowed or type(p["confidence"]) not in (int, float) or not 0 <= p["confidence"] <= 1:
                raise ValueError(f"Invalid {provider} prediction for {r['utt_id']}")
            pred.append(p["scenario"])
            confidence.append(p["confidence"])
        yield provider, "scenario", labels["scenario"], np.asarray(pred), np.asarray(confidence)


def evaluate(args):
    from src.run_exp005_arr_ablations import calibrate_joint_sw_src_iut

    records = sorted(read_rows(args.asr), key=lambda r: str(r["utt_id"]))
    folds = {f: np.array([i for i, r in enumerate(records) if r["fold"] == f], dtype=int)
             for f in FOLDS}
    unit, split_info = split_checks(records, folds)
    train, fit, cal, test = (folds[k] for k in FOLDS)
    x = np.asarray([r["features"] for r in records], dtype=float)
    d, n, h = (np.asarray([r[key] for r in records], dtype=float) for key in ("D", "N", "H"))
    if (x.shape != (len(records), len(FEATURE_NAMES)) or not np.isfinite(x).all()
            or not np.isfinite([d, n, h]).all() or np.any(n <= 0) or np.any(h < 0)
            or any(np.any(t != np.floor(t)) for t in (d, n, h))
            or np.any(d < np.abs(h - n)) or np.any(d > np.maximum(h, n))
            or not np.array_equal(x[:, FEATURE_NAMES.index("hyp_word_count")], h)):
        raise ValueError("Bad lengths, edit counts or features")
    nmax = max(80, math.ceil(1.20 * max(n[train].max(), n[fit].max())))
    hmax = min(nmax, math.ceil(np.percentile(h[fit], 98.5)))
    caps = dict(N_max=nmax, H_max=hmax,
                max_reference={k: int(n[idx].max()) for k, idx in folds.items()},
                n_outliers={k: int((n[idx] > nmax).sum()) for k, idx in folds.items()},
                over_gate={k: int((h[idx] > hmax).sum()) for k, idx in folds.items()})
    save(args.out / "bounds.json", caps)
    if caps["n_outliers"]["cal"]:
        raise ValueError("Calibration reference exceeds the frozen N_max; do not enlarge using held-out data")

    model = MatchedFeatureScorers(seed=SEED).fit(x[fit], d[fit], n[fit])
    asr = -model.predict_rho_hat(x)

    def znorm(score):
        return (score - float(score[fit].mean())) / max(float(score[fit].std()), 1e-6)

    za = znorm(asr)
    asr_table = {aw: asr_policies(asr, d, n, h, fit, cal, hmax, nmax, aw) for aw in WER}
    if any(not str(r["mic"]).strip() or r["mic"] is None for r in records):
        raise ValueError("Missing microphone")
    headset = np.array([str(records[i]["mic"]).lower() == "headset" for i in test])
    groups = dict(all=np.ones(len(test), dtype=bool), headset=headset, distant=~headset)
    clusters, cid = np.unique([str(records[i][unit]) for i in test], return_inverse=True)
    ids = np.array([str(records[i]["utt_id"]) for i in test])
    ranks = np.lexsort((ids, -asr[test]))
    ranks = ranks[h[test][ranks] <= hmax]
    scores = [dict(utt_id=r["utt_id"], fold=r["fold"], mic=r["mic"],
                   asr_score=float(asr[i]), z_asr=float(za[i]), slu={})
              for i, r in enumerate(records)]
    rows, comparisons, profiles, totals = [], [], {}, np.zeros((len(clusters), 4), dtype=np.int64)

    for provider, task, y, pred, conf in predict(records, folds, args.llm):
        branch = f"{provider}/{task}"
        print(f"{args.model} {branch} predictions ready", flush=True)
        err = (pred != y).astype(float)
        zc = znorm(conf)
        profiles[branch] = dict(
            labels=sorted(set(y.tolist())),
            missing_train_labels=sorted(set(y.tolist()) - set(y[train].tolist())),
            by_fold={name: dict(n=len(idx), errors=int(err[idx].sum()),
                                slu_err=float(err[idx].mean())) for name, idx in folds.items()
                     if provider == "TFIDF" or name != "slu_train"})
        for i, row in enumerate(scores):
            if provider != "TFIDF" and row["fold"] == "slu_train":
                continue
            row["slu"][branch] = dict(label=str(y[i]), pred=str(pred[i]), confidence=float(conf[i]),
                                      z_confidence=float(zc[i]), error=int(err[i]))

        for aw, au in product(WER, SLU):
            keys = dict(asr=args.model, provider=provider, task=task, alpha_wer=aw, alpha_slu=au)
            weight = choose_weight(za[fit], zc[fit], d[fit], n[fit], h[fit], err[fit], hmax, aw, au)
            joint = weight * za + (1 - weight) * zc
            grid = build_dfit_fst_grid(joint[fit], d[fit], n[fit], h[fit], hmax, aw, nmax,
                                       grid_size=40, Y_slu_fit=err[fit], alpha_slu=au)
            slu_grid = build_dfit_fst_grid(conf[fit], d[fit], n[fit], h[fit], 10**9, 1., nmax,
                                           grid_size=40, Y_slu_fit=err[fit], alpha_slu=au)

            def iut(split):
                return calibrate_joint_sw_src_iut(joint[cal], d[cal], n[cal], h[cal], err[cal],
                                                  grid, hmax, nmax, aw, au, delta=DELTA,
                                                  split_delta=split, n_perms=R, seed=SEED)

            shared, halved = iut(False), iut(True)
            if shared["steps_passed"] < halved["steps_passed"]:
                raise AssertionError("Non-nested IUT")
            sgr = calibrate_sgr_clopper_pearson(conf[cal], err[cal], slu_grid,
                                              alpha_slu=au, delta=DELTA, mode="fst")
            asr_grid, asr_methods = asr_table[aw]
            methods = [(SHARED, shared, joint, grid), ("split_delta_half", halved, joint, grid),
                       ("sgr_slu", sgr, conf, slu_grid)]
            methods += [(name, policy, asr, asr_grid) for name, policy in asr_methods.items()]
            all_bad_wer = d[test].sum() / n[test].sum() > aw
            all_bad_slu = err[test].mean() > au
            for method, policy, score, seq in methods:
                selected = (score[test] >= policy["lambda_hat"]) & (h[test] <= policy["H_max"])
                measurements = {g: metrics(d[test], n[test], err[test], selected, group)
                                for g, group in groups.items()}
                overall = measurements["all"]
                active = bool(overall["m_acc"])
                bad_w = active and overall["cwer"] > aw
                bad_u = active and overall["slu_err"] > au
                rescue = method == SHARED and active and (all_bad_wer or all_bad_slu) and not (bad_w or bad_u)
                rows.append(dict(**keys, method=method, weight=weight if score is joint else None,
                                 calibration=policy, fit_grid=seq.tolist(), test=measurements,
                                 reject_all=math.isinf(policy["lambda_hat"]), active=active,
                                 violates_wer=bad_w, violates_slu=bad_u, violates_either=bad_w or bad_u,
                                 accept_all_violates_wer=bool(all_bad_wer),
                                 accept_all_violates_slu=bool(all_bad_slu),
                                 accept_all_violates=bool(all_bad_wer or all_bad_slu),
                                 binding_rescue=bool(rescue)))
                if method != SHARED:
                    continue
                matched = np.zeros(len(test), dtype=bool)
                matched[ranks[:overall["m_acc"]]] = True
                m = metrics(d[test], n[test], err[test], matched, groups["all"])
                counts = np.zeros_like(totals)
                np.add.at(counts, cid, np.column_stack([selected, selected * err[test],
                                                        matched, matched * err[test]]).astype(int))
                totals += counts
                comparisons.append(dict(**keys, active=active, binding_rescue=bool(rescue),
                                        both_acc=int((selected & matched).sum()),
                                        both_errors=int(err[test][selected & matched].sum()),
                                        joint_cwer=overall["cwer"], matched_cwer=m["cwer"],
                                        **paired(counts)))

    if len(rows) != 10 * len(WER) * len(SLU) * len(profiles):
        raise AssertionError("Missing cells")
    with (args.out / "scores.jsonl").open("w", encoding="utf-8") as f:
        for item in scores:
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    metadata = dict(asr=args.model, **caps, split_info=split_info, profiles=profiles,
                    split_sizes={k: len(idx) for k, idx in folds.items()},
                    mic_by_fold={k: dict(Counter(records[i]["mic"] for i in idx))
                                 for k, idx in folds.items()},
                    observed_bounds_ok=not any(caps["n_outliers"].values()))
    write_outputs(args.out, metadata, rows, comparisons, unit, clusters.tolist(), totals)


def write_outputs(out, metadata, rows, comparisons, unit, clusters, totals):
    save(out/'cells.json',rows)
    save(out/'paired.json',comparisons)
    save(out/'metadata.json',metadata)
    save(out/'paired_counts.json',dict(unit=unit,clusters=clusters,counts=totals))
    export(out,rows,comparisons,totals)


def export(out,rows,comparisons,totals):
    out.mkdir(exist_ok=True,parents=True)
    methods=sorted({r['method'] for r in rows})
    stats={m:summarize([r for r in rows if r['method']==m]) for m in methods}
    shared=[r for r in rows if r['method']==SHARED]
    branches=sorted({(r['asr'],r['provider'],r['task']) for r in shared})
    breakdown={'/'.join(k):summarize([r for r in shared if tuple(r[x] for x in KEYS[:3])==k]) for k in branches}
    rescues=[r for r in shared if r['binding_rescue']]
    summary=dict(methods=stats,matched=paired(totals),shared_by_system=breakdown,
                 binding=summarize(rescues),rescue_causes=dict(Counter(
                     'both' if r['accept_all_violates_slu'] and r['accept_all_violates_wer'] else
                     'wer' if r['accept_all_violates_wer'] else 'slu' for r in rescues)))
    save(out/'summary.json',summary)
    flat=[]
    for r in rows:
        meta={k:v for k,v in r.items() if k not in ('calibration','fit_grid','test')}
        pol=r['calibration']
        for mic in DEVICES:
            threshold=pol['lambda_hat']
            flat.append(dict(**meta,mic=mic,threshold=threshold if threshold is not None and math.isfinite(threshold) else None,
                             h_max=pol['H_max'],steps=pol.get('steps_passed'),**r['test'][mic]))
    write_csv(out/'cells.csv',flat)
    write_csv(out/'matched.csv',comparisons)
    return summary


def combine(folders,out):
    rows=[];comparisons=[]; totals=None
    for folder in folders:
        rows+=json.loads((folder/'cells.json').read_text())
        comparisons+=json.loads((folder/'paired.json').read_text())
        t=json.loads((folder/'paired_counts.json').read_text())
        if totals is None:
            assert t['unit']=='speaker_id'
            ids=t['clusters']; totals=np.array(t['counts'])
        else:
            assert t['clusters']==ids and t['unit']=='speaker_id'
            totals+=np.array(t['counts'])
    assert len(rows)==1280 and len(comparisons)==128
    return export(out,rows,comparisons,totals)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--asr',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--model')
    ap.add_argument('--llm',action='append',default=[])
    ap.add_argument('--combine',nargs='+',type=Path)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if args.combine:combine(args.combine,args.out)
    else:evaluate(args)
