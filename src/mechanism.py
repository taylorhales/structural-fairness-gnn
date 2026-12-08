"""Neighborhood mismatch: the mechanism behind graph-attributable harm, across constructions,
and a fallback method built on it (MIMIC-IV, saved predictions only: no retraining).

Usage (from the repo root, after the Demo 2 runs and the graph-construction sweep):
    python src/mechanism.py
    python src/mechanism.py --models gat,degfair --graphs clinical_knn10,labs_knn10

Mismatch, for each admission in a graph:
    mismatch = own MLP risk score - edge-weighted mean MLP risk score of its neighbors
A large positive mismatch means the admission looks riskier than its neighborhood, so message
passing should pull its score down. It uses no labels, so it can be computed at prediction
time. Isolated admissions have no neighborhood (mismatch undefined).

Writes to --out (default results/mechanism/):
  1. mechanism.md/.csv   per graph x model, pooled over 5 splits (test set): correlation
                         between mismatch and the GNN-minus-MLP score shift; mismatch and
                         neighbors' readmission rate for HARMED patients (readmitted, caught by
                         the MLP, missed by the GNN) vs. those both models caught; and which
                         degree group the harmed patients fall in. If the mechanism holds,
                         harmed patients have high mismatch in every graph even though their
                         degree group changes with the construction.
  2. groupfree.md/.csv   group-free comparison: delta (same formula as delta_g) for mismatch
                         tertiles instead of degree groups, plus harmed/helped counts. Mismatch
                         tertiles mean the same thing in every graph.
  3. gated.md/.csv       mismatch-gated fallback: use the MLP's prediction for isolated
                         admissions and for the share q of admissions with the highest mismatch,
                         the GNN's otherwise. q is chosen on VALIDATION (smallest q whose
                         high-mismatch delta is <= 0.005), then the threshold is set on
                         validation for 80% sensitivity, as for every model. Test results vs.
                         the GNN alone, the MLP, and XGBoost.
  4. tradeoff.md/.csv    the gate at EVERY q on the grid (test set; threshold still set on
                         validation): AUROC and high-mismatch delta, to show the accuracy-harm
                         trade-off instead of one tolerance. q = 1 is the MLP alone; q = 0 sends
                         only isolated admissions to the MLP.
  shift_by_mismatch.png  mean GNN-minus-MLP score shift by mismatch decile, one panel per graph
  tradeoff.png           AUROC vs. high-mismatch delta as q goes from 0 to 1, one panel per graph

--mismatch-model (default mlp) computes mismatch from another no-graph model's scores
(logreg or xgb) while the MLP stays the reference for every delta. This checks that the
high-mismatch harm isn't built in: if mismatch and the reference both come from the MLP,
patients whose MLP score happens to be high are over-selected, and almost any other model
would look worse on them (regression to the mean). With another model, that coincidence goes
away. Non-default runs write to results/mechanism_<model>/ so the default results stay as is.

--calibrate platt (default none) recalibrates every model's scores on the validation
set before anything else (mismatch, gate, thresholds), so the GNN and the MLP are on the same
probability scale when the gate mixes them. Platt keeps each model's ranking, so single-model
results are unchanged (isotonic is left out: its ties shift the 80%-sensitivity threshold); only the gate (which mixes two models) and mismatch values can move.
Calibrated runs write to results/mechanism_<model>_<method>/.

Neighbors' readmission rate uses training labels only (diagnostic, not used by the method).
Everything written is aggregate; nothing patient-level.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from common import (GNNS, NAME, auroc, calibrate, delta, fmt, fnr, load_graph, load_preds,
                    md_table, ms, neighbor_mean, threshold_for_sensitivity)

GRAPHS = ["clinical_knn10", "clinical_knn5", "clinical_knn20", "clinical_knn50",
          "clinical_knn10_mutual", "clinical_k1", "clinical_knn10_unw",
          "labs_knn10", "diagnoses_knn10", "medications_knn10"]
Q_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def tertile_groups(mismatch, mask):
    """'isolated', or low/mid/high mismatch tertile, with cut points from `mask` rows."""
    g = np.full(len(mismatch), "isolated", dtype=object)
    ok = ~np.isnan(mismatch)
    cuts = np.quantile(mismatch[mask & ok], [1 / 3, 2 / 3]) if (mask & ok).sum() >= 3 else [0, 0]
    g[ok] = np.where(mismatch[ok] <= cuts[0], "low",
                     np.where(mismatch[ok] <= cuts[1], "mid", "high"))
    return g


def gate(mismatch, s_mlp, s_gnn, q, ref_mask):
    """Use the MLP for isolated nodes and the top-q share by mismatch (cut from ref_mask)."""
    iso = np.isnan(mismatch)
    if q <= 0:
        use_mlp = iso.copy()
    elif q >= 1:
        use_mlp = np.ones(len(mismatch), bool)
    else:
        cut = np.quantile(mismatch[ref_mask & ~iso], 1 - q)
        use_mlp = iso | (np.nan_to_num(mismatch, nan=-np.inf) > cut)
    return np.where(use_mlp, s_mlp, s_gnn), use_mlp


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/paths.yaml")
    ap.add_argument("--demo", action="store_true",
                    help="use the MIMIC-IV Demo runs (quick check that the analysis runs)")
    ap.add_argument("--graphs", default=",".join(GRAPHS))
    ap.add_argument("--models", default=",".join(GNNS))
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tolerance", type=float, default=0.005,
                    help="largest validation high-mismatch delta the gate accepts")
    ap.add_argument("--mismatch-model", default="mlp", choices=["mlp", "logreg", "xgb"],
                    help="no-graph model whose scores define mismatch (MLP stays the reference)")
    ap.add_argument("--calibrate", default="none", choices=["none", "platt"],
                    help="recalibrate scores on validation before gating")
    ap.add_argument("--out", default=None,
                    help="default results/mechanism, or results/mechanism_<model>[_<method>]")
    args = ap.parse_args()

    data = Path(yaml.safe_load(open(args.config))["work_dir"]) / ("demo" if args.demo else "full")
    mm = args.mismatch_model
    cal = args.calibrate
    default_out = "results/mechanism" if mm == "mlp" else f"results/mechanism_{mm}"
    if cal != "none":
        default_out = f"results/mechanism_{mm}_{cal}"
    out = Path(args.out or default_out)
    MM_NAME = {"mlp": "MLP", "logreg": "logistic regression", "xgb": "XGBoost"}[mm]
    out.mkdir(parents=True, exist_ok=True)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    graphs = [g.strip() for g in args.graphs.split(",") if g.strip()]

    # XGBoost reference (doesn't use the graph): test AUROC per split from the baseline runs.
    xgb_auc = {}
    for k in range(args.splits):
        run = data / "runs" / "clinical_knn10" / f"split{k}_seed{args.seed}"
        if (run / "xgb_preds.parquet").exists():
            d = pd.read_parquet(run / "xgb_preds.parquet")
            t = d["split"] == "test"
            xgb_auc[k] = auroc(d.loc[t, "label"].to_numpy(), d.loc[t, "score"].to_numpy())

    mech_rows, gf_rows, gated_rows, shift_curves, curve_rows = [], [], [], {}, []
    warned = set()
    for graph in graphs:
        if not (data / "graphs" / graph / "nodes.parquet").exists():
            print(f"skipping {graph}: graph not built")
            continue
        meta, splits, nodes, ei, w = load_graph(data, graph)
        ids, n = meta["hadm_id"].to_numpy(), len(meta)
        y_all = meta["label"].to_numpy()
        src, dst = ei
        deg_group = nodes["degree_tertile"].fillna("isolated").to_numpy()

        for m in models:
            pooled, gf, gt = [], [], []
            for k in range(args.splits):
                run = data / "runs" / graph / f"split{k}_seed{args.seed}"
                mlp = load_preds(run, "mlp", ids)
                gnn = load_preds(run, m, ids)
                if mlp is None or gnn is None:
                    continue
                split = splits[f"split_{k}"].to_numpy()
                test, val, train = split == "test", split == "val", split == "train"
                s_mlp, s_gnn = mlp["score"].to_numpy(float), gnn["score"].to_numpy(float)
                p_mlp, p_gnn = mlp["pred"].to_numpy(), gnn["pred"].to_numpy()
                if cal != "none":
                    s_mlp = calibrate(s_mlp, y_all, val, cal)
                    s_gnn = calibrate(s_gnn, y_all, val, cal)
                    p_mlp = (s_mlp >= threshold_for_sensitivity(y_all[val], s_mlp[val])).astype(int)
                    p_gnn = (s_gnn >= threshold_for_sensitivity(y_all[val], s_gnn[val])).astype(int)

                if mm == "mlp":
                    s_ref = s_mlp
                else:
                    # no-graph model: same predictions whatever the graph, so fall back to
                    # the baseline graph's run folder if this graph's folder doesn't have it
                    ref = load_preds(run, mm, ids)
                    if ref is None:
                        ref = load_preds(data / "runs" / "clinical_knn10" /
                                         f"split{k}_seed{args.seed}", mm, ids)
                    if ref is None or ref["score"].isna().any():
                        if (graph, k) not in warned:
                            print(f"skipping {graph} split {k}: no {mm} predictions")
                            warned.add((graph, k))
                        continue
                    s_ref = calibrate(ref["score"].to_numpy(float), y_all, val, cal)
                nbr_ref = neighbor_mean(s_ref, src, dst, w, n)
                mismatch = s_ref - nbr_ref                      # NaN for isolated nodes
                y_train = np.where(train, y_all, np.nan).astype(float)
                nbr_rate = neighbor_mean(y_train, src, dst, w, n)

                # ---- 1. mechanism (test set)
                pos = test & (y_all == 1)
                outcome = np.select(
                    [(p_mlp == 1) & (p_gnn == 0), (p_mlp == 0) & (p_gnn == 1),
                     (p_mlp == 1) & (p_gnn == 1)], ["harmed", "helped", "both caught"],
                    "both missed")
                pooled.append(pd.DataFrame({
                    "mismatch": mismatch[test], "shift": (s_gnn - s_mlp)[test],
                    "nbr_rate": nbr_rate[test], "outcome": np.where(pos, outcome, "")[test],
                    "degree": deg_group[test]}))

                # ---- 2. group-free: mismatch tertiles (cuts from this split's test set)
                mg = tertile_groups(mismatch, test)
                yt, mgt = y_all[test], mg[test]
                row = {"split": k}
                for g in ["isolated", "low", "mid", "high"]:
                    has_pos = ((mgt == g) & (yt == 1)).sum() >= 5
                    row[g] = delta(mgt, yt, p_gnn[test], p_mlp[test], g) if has_pos else np.nan
                row["harmed"] = int(((outcome == "harmed") & pos).sum())
                row["helped"] = int(((outcome == "helped") & pos).sum())
                row["harmed_high"] = int(((outcome == "harmed") & pos & (mg == "high")).sum())
                gf.append(row)

                # ---- 3. gated fallback: choose q on validation
                mg_val = tertile_groups(mismatch, val)
                chosen = 1.0
                for q in Q_GRID:
                    sc, _ = gate(mismatch, s_mlp, s_gnn, q, val)
                    thr = threshold_for_sensitivity(y_all[val], sc[val])
                    pv = (sc >= thr).astype(int)
                    d_hi = delta(mg_val[val], y_all[val], pv[val], p_mlp[val], "high")
                    if not np.isnan(d_hi) and d_hi <= args.tolerance:
                        chosen = q
                        break
                sc, used = gate(mismatch, s_mlp, s_gnn, chosen, val)
                thr = threshold_for_sensitivity(y_all[val], sc[val])
                p_gate = (sc >= thr).astype(int)
                yt = y_all[test]
                res = {"split": k, "q": chosen, "share_mlp": float(used[test].mean())}
                for name, s, p in [("gnn", s_gnn, p_gnn), ("gated", sc, p_gate),
                                   ("mlp", s_mlp, p_mlp)]:
                    res[f"{name}_auroc"] = auroc(yt, s[test])
                    res[f"{name}_fnr"] = fnr(yt, p[test])
                    for g in ["isolated", "low", "high"]:
                        ok = ((deg_group[test] == g) & (yt == 1)).sum() >= 5
                        res[f"{name}_dg_{g}"] = (delta(deg_group[test], yt, p[test],
                                                       p_mlp[test], g) if ok else np.nan)
                    res[f"{name}_dmis_high"] = delta(mgt, yt, p[test], p_mlp[test], "high")
                res["xgb_auroc"] = xgb_auc.get(k, np.nan)
                gt.append(res)

                # ---- 4. trade-off: the gate at every q (descriptive, test set)
                for q in Q_GRID:
                    sc_q, used_q = gate(mismatch, s_mlp, s_gnn, q, val)
                    thr = threshold_for_sensitivity(y_all[val], sc_q[val])
                    p_q = (sc_q >= thr).astype(int)
                    ok_low = ((deg_group[test] == "low") & (yt == 1)).sum() >= 5
                    curve_rows.append({
                        "graph": graph, "model": NAME[m], "split": k, "q": q,
                        "share_mlp": float(used_q[test].mean()),
                        "auroc": auroc(yt, sc_q[test]),
                        "dmis_high": delta(mgt, yt, p_q[test], p_mlp[test], "high"),
                        "dg_low": (delta(deg_group[test], yt, p_q[test], p_mlp[test], "low")
                                   if ok_low else np.nan),
                        "mlp_auroc": res["mlp_auroc"], "xgb_auroc": res["xgb_auroc"]})

            if not pooled:
                continue
            P = pd.concat(pooled)
            ok = ~P["mismatch"].isna()
            rho = spearmanr(P.loc[ok, "mismatch"], P.loc[ok, "shift"]).correlation
            H, C = P[P.outcome == "harmed"], P[P.outcome == "both caught"]
            Hp = P[P.outcome == "helped"]
            hd = H["degree"].value_counts(normalize=True)
            mech_rows.append({
                "graph": graph, "model": NAME[m], "spearman_mismatch_shift": rho,
                "harmed_n": len(H), "helped_n": int((P.outcome == "helped").sum()),
                "mismatch_harmed": H["mismatch"].mean(), "mismatch_helped": Hp["mismatch"].mean(),
                "nbr_rate_harmed": H["nbr_rate"].mean(), "nbr_rate_caught": C["nbr_rate"].mean(),
                **{f"harmed_share_{g}": float(hd.get(g, 0.0))
                   for g in ["isolated", "low", "mid", "high"]}})
            # shift by mismatch decile (pooled), for the plot
            q = P.loc[ok].copy()
            q["decile"] = pd.qcut(q["mismatch"].rank(method="first"), 10, labels=False)
            shift_curves[(graph, m)] = q.groupby("decile")["shift"].mean().to_numpy()

            G = pd.DataFrame(gf)
            gfr = {"graph": graph, "model": NAME[m]}
            for g in ["isolated", "low", "mid", "high"]:
                gfr[f"{g}_mean"], gfr[f"{g}_std"] = ms(G[g])
                gfr[f"{g}_pos"] = int((G[g] > 0).sum())
                gfr[f"{g}_n"] = int(G[g].notna().sum())
            gfr["harmed"], gfr["helped"] = int(G["harmed"].sum()), int(G["helped"].sum())
            gfr["harmed_in_high_share"] = G["harmed_high"].sum() / max(G["harmed"].sum(), 1)
            gf_rows.append(gfr)

            T = pd.DataFrame(gt)
            gr = {"graph": graph, "model": NAME[m], "q_values": "/".join(f"{v:g}" for v in T.q)}
            for c in T.columns:
                if c not in ("split", "q"):
                    gr[f"{c}_mean"], gr[f"{c}_std"] = ms(T[c])
            gr["gated_minus_xgb_mean"], _ = ms(T["gated_auroc"] - T["xgb_auroc"])
            gated_rows.append(gr)

    M, GF, GT = pd.DataFrame(mech_rows), pd.DataFrame(gf_rows), pd.DataFrame(gated_rows)
    if M.empty:
        raise SystemExit("No predictions found for the requested graphs and models.")
    M.to_csv(out / "mechanism.csv", index=False)
    GF.to_csv(out / "groupfree.csv", index=False)
    GT.to_csv(out / "gated.csv", index=False)
    CR = pd.DataFrame(curve_rows)
    TO = (CR.groupby(["graph", "model", "q"], sort=False)
          .agg(share_mlp=("share_mlp", "mean"), auroc_mean=("auroc", "mean"),
               auroc_std=("auroc", "std"), dmis_high_mean=("dmis_high", "mean"),
               dmis_high_std=("dmis_high", "std"), dg_low_mean=("dg_low", "mean"),
               mlp_auroc=("mlp_auroc", "mean"), xgb_auroc=("xgb_auroc", "mean"))
          .reset_index())
    TO.to_csv(out / "tradeoff.csv", index=False)

    # ---------------------------------------------------------------- markdown
    md = ["# Mechanism: neighborhood mismatch (MIMIC-IV, test sets pooled over splits)\n",
          f"Mismatch = own {MM_NAME} score − neighbors' mean {MM_NAME} score. Shift = GNN score − MLP score. "
          "Harmed = readmitted, caught by the MLP, missed by the GNN; helped = the reverse. A negative correlation "
          "means admissions that look riskier than their neighbors get pulled down.\n"]
    md.append(md_table(
        ["Graph", "Model", "ρ(mismatch, shift)", "Harmed / helped", "Mismatch: harmed vs. helped",
         "Nbr readmit rate: harmed vs. caught", "Harmed by degree group (iso/low/mid/high)"],
        [[r.graph, r.model, fmt(r.spearman_mismatch_shift), f"{r.harmed_n} / {r.helped_n}",
          f"{fmt(r.mismatch_harmed)} vs. {fmt(r.mismatch_helped)}",
          f"{fmt(r.nbr_rate_harmed)} vs. {fmt(r.nbr_rate_caught)}",
          " / ".join(f"{100 * r[f'harmed_share_{g}']:.0f}%"
                     for g in ["isolated", "low", "mid", "high"])]
         for _, r in M.iterrows()]))
    (out / "mechanism.md").write_text("\n".join(md))

    md = ["# Group-free comparison: Δ by mismatch tertile (MIMIC-IV)\n",
          "Same formula as Δg, but groups are mismatch tertiles (cut on each split's test set), "
          "which mean the same thing in every graph. Cells: mean ± std over splits (splits "
          "where Δ > 0). 'Harmed in high' = share of harmed patients in the high-mismatch "
          "tertile (one third would be chance).\n"]
    md.append(md_table(
        ["Graph", "Model", "Δ isolated", "Δ low mismatch", "Δ mid", "Δ high mismatch",
         "Harmed / helped", "Harmed in high"],
        [[r.graph, r.model,
          *[f"{fmt(r[f'{g}_mean'], r[f'{g}_std'])} ({r[f'{g}_pos']}/{r[f'{g}_n']})"
            if r[f"{g}_n"] else "–" for g in ["isolated", "low", "mid", "high"]],
          f"{r.harmed} / {r.helped}", f"{100 * r.harmed_in_high_share:.0f}%"]
         for _, r in GF.iterrows()]))
    (out / "groupfree.md").write_text("\n".join(md))

    md = ["# Mismatch-gated fallback (MIMIC-IV, test set, mean ± std over splits)\n",
          f"The gate sends isolated admissions and the top-q share by mismatch to the MLP; q is "
          f"the smallest value on the grid whose VALIDATION high-mismatch Δ ≤ {args.tolerance}. "
          "Δ columns are relative to the MLP (positive = more misses than the MLP). "
          "XGBoost needs no graph and is the bar to beat.\n"]
    md.append(md_table(
        ["Graph", "Model", "q per split", "AUROC: GNN → gated (MLP, XGBoost)",
         "Low-degree Δg: GNN → gated", "High-degree Δg: GNN → gated",
         "High-mismatch Δ: GNN → gated"],
        [[r.graph, r.model, r.q_values,
          f"{fmt(r.gnn_auroc_mean)} → {fmt(r.gated_auroc_mean)} "
          f"({fmt(r.mlp_auroc_mean)}, {fmt(r.xgb_auroc_mean)})",
          f"{fmt(r.gnn_dg_low_mean, sign=True)} → {fmt(r.gated_dg_low_mean, sign=True)}",
          f"{fmt(r.gnn_dg_high_mean, sign=True)} → {fmt(r.gated_dg_high_mean, sign=True)}",
          f"{fmt(r.gnn_dmis_high_mean, sign=True)} → {fmt(r.gated_dmis_high_mean, sign=True)}"]
         for _, r in GT.iterrows()]))
    (out / "gated.md").write_text("\n".join(md))

    show_q = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0]
    md = ["# Accuracy-harm trade-off of the gate (MIMIC-IV, test set, mean over splits)\n",
          f"Mismatch from {MM_NAME} scores. Each cell: AUROC / high-mismatch Δ vs. the MLP "
          "(positive = more misses than the MLP) when the top-q share by mismatch, plus "
          "isolated admissions, go to the MLP. q = 1 is the MLP alone. This is descriptive: "
          "q is not chosen on the test set.\n"]
    rows = []
    for (g, mo), d in TO.groupby(["graph", "model"], sort=False):
        d = d.set_index("q")
        rows.append([g, mo, *[f"{fmt(d.auroc_mean[q])} / {fmt(d.dmis_high_mean[q], sign=True)}"
                              if q in d.index else "–" for q in show_q],
                     fmt(d.xgb_auroc.iloc[0])])
    md.append(md_table(["Graph", "Model", *[f"q = {q:g}" for q in show_q], "XGBoost AUROC"],
                       rows))
    (out / "tradeoff.md").write_text("\n".join(md))

    # ---------------------------------------------------------------- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    gs = list(dict.fromkeys(g for g, _ in shift_curves))
    ncols = min(5, len(gs))
    nrows = int(np.ceil(len(gs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.0 * nrows),
                             sharey=True, squeeze=False)
    colors = dict(zip(GNNS, plt.cm.tab10(np.arange(len(GNNS)))))
    for ax, g in zip(axes.ravel(), gs):
        for m in models:
            if (g, m) in shift_curves:
                ax.plot(np.arange(1, 11), shift_curves[(g, m)], marker="o", ms=3,
                        color=colors[m], label=NAME[m])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(g, fontsize=10)
        ax.set_xticks([1, 5, 10])
    for ax in axes.ravel()[len(gs):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Mismatch decile (10 = riskiest vs. neighbors)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean GNN − MLP score")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(models), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "shift_by_mismatch.png", dpi=160)
    plt.close(fig)

    gs = list(dict.fromkeys(TO.graph))
    ncols = min(5, len(gs))
    nrows = int(np.ceil(len(gs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.2 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    name_to_key = {NAME[k]: k for k in GNNS}
    for ax, g in zip(axes.ravel(), gs):
        d = TO[TO.graph == g]
        for mo, dm in d.groupby("model", sort=False):
            c = colors[name_to_key[mo]]
            ax.plot(dm.dmis_high_mean, dm.auroc_mean, marker="o", ms=3, color=c, label=mo)
            first = dm[dm.q == 0.0]
            ax.plot(first.dmis_high_mean, first.auroc_mean, marker="o", ms=7, mfc="white",
                    color=c)
        ax.axhline(d.mlp_auroc.mean(), color="gray", lw=0.8, ls="--")
        ax.axhline(d.xgb_auroc.mean(), color="black", lw=0.8, ls=":")
        ax.axvline(0, color="gray", lw=0.6)
        ax.set_title(g, fontsize=10)
    for ax in axes.ravel()[len(gs):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("High-mismatch Δ vs. MLP")
    for ax in axes[:, 0]:
        ax.set_ylabel("Test AUROC")
    h, l = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color="gray", ls="--"), Line2D([], [], color="black", ls=":"),
          Line2D([], [], marker="o", mfc="white", color="gray", ls="")]
    l += ["MLP alone (q = 1)", "XGBoost", "q = 0"]
    fig.tight_layout()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=min(len(l), 5),
               frameon=False)
    fig.savefig(out / "tradeoff.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    for f in ["mechanism.md", "groupfree.md", "gated.md", "tradeoff.md"]:
        print((out / f).read_text())
    print(f"Wrote tables and plot to {out}/")


if __name__ == "__main__":
    main()
