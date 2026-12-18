"""Histograms of the starting loss of the initial-noise adjustment and of SAIL, memorized against background samples.

    python loss_histogram.py --out outputs/finetune_eval
    python loss_histogram.py --out outputs/finetune_v2_eval

The starting loss of a video is the loss of its normal initial noise (seed of `main.py batch`) before any optimizer
step, read from the JSON logs that `main.py batch` writes next to every noise / SAIL video (<out>/<experiment>/<index>.json):
  - noise: ||eps_cond - eps_null|| per frame;
  - SAIL:  ||eps~(x + d)|| + alpha ||x|| per frame;
  - SAIL (paper loss), sail_diff: ||eps~(x + d) - eps~(x)|| + alpha ||x|| per frame.
A video is changed only if this loss is above the threshold (noise: --target, SAIL: --sail-thres, sail_diff:
--sail-diff-thres), so the histograms show
which threshold leaves which videos alone. The double plots put the memorization of the video made without mitigation
(GSSCD, OFS-k, OFS-k NMF from <out>/metrics.csv) under the histogram, against the same loss. The starting loss does not depend on the threshold or on the update rule, so any
folder of the family has it (noise, noise_above, noise_t0.5, ...; sail, sail_above, sail_t3.7, ...): the one with the
most logs is used.

Writes to --save-to (default <out>/plots_loss):
  loss_histogram_<reduce>.png/.pdf     the histograms (one panel per method)
  loss_vs_<metric>_<reduce>.png/.pdf   the double plots: histogram on top, the metric against the loss below
  loss_histogram_<reduce>.csv          every video: videoid, role, noise, sail and its metrics without mitigation
  loss_thresholds_<reduce>.csv         for the threshold of every run in <out>: % of the memorized / background videos
                                       above it (changed by the method)
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from memorization_eval import (BACKGROUND_COLOR, MEMORIZED_COLOR, MUTED, pyplot, read_sheet, result_file,
                               save_figures, threshold_variant)

# (folder of the experiment, the methods of the family, the panel title, the x label)
FAMILIES = {
    "noise": (("noise", "noise_above"), "Noise", "||eps_cond - eps_null|| at the start"),
    "sail": (("sail", "sail_above"), "SAIL", "||eps~(x + d)|| + alpha ||x|| at the start"),
    "sail_diff": (("sail_diff", "sail_diff_above"), "SAIL (paper loss)", "||eps~(x + d) - eps~(x)|| + alpha ||x|| at the start"),
}
ROLES = [("memorized", "Duplicated", MEMORIZED_COLOR), ("background", "Background", BACKGROUND_COLOR)]
REDUCE = {"max": "highest frame", "mean": "mean over the frames"}


def family_folders(out, members):
    """The folders of <out> of one family (its methods and their threshold variants), with the number of JSON logs."""
    folders = []
    for path in sorted(glob.glob(os.path.join(out, "*"))):
        name = os.path.basename(path)
        variant = threshold_variant(name)
        if os.path.isdir(path) and (name in members or (variant and variant[0] in members)):
            folders.append((name, len(glob.glob(os.path.join(path, "*.json")))))
    return folders


def starting_loss(path, reduce):
    """The loss of the first optimizer step (step 0 of the first initial noise: the normal one), over the frames."""
    with open(path) as f:
        log = json.load(f)
    trace = log.get("trace")
    if not trace or not trace[0].get("loss"):  # (noise in batch mode: no per-sample optimization)
        return np.nan, log.get("threshold")
    frames = np.asarray(trace[0]["loss"][0], dtype=float)
    return float(frames.max() if reduce == "max" else frames.mean()), log.get("threshold")


def read_family(out, family, ids, reduce):
    """{videoid: starting loss} of one family, from its folder with the most logs, and the thresholds of all its folders
    (each read from the logs: a base folder made with the default threshold has it there too)."""
    members = FAMILIES[family][0]
    folders = [(name, n) for name, n in family_folders(out, members) if n > 0]
    if not folders:
        print(f"{family}: no JSON logs in {out}/{{{','.join(members)}}}[_t...]: skipped")
        return None, []
    thresholds = set()
    for name, _ in folders:
        first = sorted(glob.glob(os.path.join(out, name, "*.json")))[0]
        threshold = starting_loss(first, reduce)[1]
        if threshold is not None:
            thresholds.add(float(threshold))
    source = max(folders, key=lambda f: f[1])[0]
    losses = {}
    for videoid in ids:
        path = os.path.join(out, source, f"{videoid}.json")
        if os.path.exists(path):
            losses[videoid] = starting_loss(path, reduce)[0]
    missing = len(ids) - sum(np.isfinite(v) for v in losses.values())
    print(f"{family}: starting losses from {out}/{source}/" + (f" ({missing} of {len(ids)} videos missing)" if missing else ""))
    return losses, sorted(thresholds)


NOTE = ("Loss of the normal initial noise, before any step. A video is changed only if its loss is above the method's "
        "threshold")


def draw_histogram(ax, table, family, edges):
    """Duplicated and background videos on one panel, both on the same bins."""
    for role, label, color in ROLES:
        v = table.loc[table["role"] == role, family].dropna()
        if v.empty:
            continue
        ax.hist(v, bins=edges, color=color, alpha=0.35, histtype="stepfilled", linewidth=0)
        ax.hist(v, bins=edges, color=color, histtype="step", linewidth=1.8,
                label=f"{label} (n = {len(v)}, median {v.median():.3g})")
    ax.set_ylabel("Videos")
    ax.legend(frameon=False, loc="upper right", fontsize=10.5)


def families_of(table):
    return [f for f in FAMILIES if table[f].notna().any()]


def add_note(fig, reduce, extra=""):
    fig.text(0.01, -0.01, NOTE + (" (every method compares it with the highest frame)." if reduce == "max" else ".")
             + extra, fontsize=9.5, color=MUTED, va="top")


def plot(table, reduce, bins, plt):
    families = families_of(table)
    fig, axes = plt.subplots(1, len(families), figsize=(7.5 * len(families), 5.4), squeeze=False)
    for ax, family in zip(axes[0], families):
        _, title, xlabel = FAMILIES[family]
        draw_histogram(ax, table, family, np.histogram_bin_edges(table[family].dropna(), bins=bins))
        ax.set_title(title, loc="left")
        ax.set_xlabel(f"{xlabel} ({REDUCE[reduce]})")
    add_note(fig, reduce)
    fig.tight_layout()
    return fig


def plot_metric(table, column, title, threshold, reduce, bins, plt):
    """Double plot per method: the histogram of the starting loss on top and, on the same x axis, the memorization
    score of the video made without mitigation (each point one video) below, with the line from which it counts as
    copied. The legend gives the rank correlation (Spearman) of loss and score in each role."""
    families = families_of(table)
    fig, axes = plt.subplots(2, len(families), figsize=(7.5 * len(families), 9), squeeze=False, sharex="col",
                             gridspec_kw={"height_ratios": [1, 1.6]})
    for c, family in enumerate(families):
        _, method, xlabel = FAMILIES[family]
        top, bottom = axes[0][c], axes[1][c]
        draw_histogram(top, table, family, np.histogram_bin_edges(table[family].dropna(), bins=bins))
        top.set_title(method, loc="left")
        for role, label, color in ROLES:
            rows = table[(table["role"] == role)][[family, column]].dropna()
            if rows.empty:
                continue
            rho = rows[family].corr(rows[column], method="spearman") if len(rows) > 2 else np.nan
            bottom.scatter(rows[family], rows[column], s=24, color=color, alpha=0.7, edgecolors="white",
                           linewidths=0.5, label=f"{label} (n = {len(rows)}, Spearman {rho:.2f})")
        bottom.axhline(threshold, color=MUTED, linestyle=(0, (2, 2)), linewidth=1.2, label=f"Copied from {threshold:g}")
        bottom.set_xlabel(f"{xlabel} ({REDUCE[reduce]})")
        bottom.set_ylabel(f"{title.split(' (')[0]}, no mitigation")
        bottom.legend(frameon=False, loc="best", fontsize=10)
    fig.suptitle(f"{title} against the starting loss", x=0.01, ha="left", fontsize=14)
    add_note(fig, reduce, "\nOFS NMF: only the videos with a window left after the natural motion filter."
             if column.endswith("_nmf") else "")
    fig.tight_layout()
    return fig


def metric_columns(metrics):
    """(column, title, copied-from line) of GSSCD, OFS-k and OFS-k NMF, as far as metrics.csv has them."""
    found = [("gsscd", "GSSCD (content)", "gsscd")]
    for column in metrics.columns:
        k = re.fullmatch(r"ofs_(\d+)", column)
        if k:
            found += [(column, f"OFS-{k.group(1)} (motion)", "ofs"),
                      (f"{column}_nmf", f"OFS-{k.group(1)} NMF (motion, natural motion filter)", "ofs")]
    return [f for f in found if f[0] in metrics.columns]


def above_table(table, thresholds):
    rows = []
    for family, values in thresholds.items():
        for t in values:
            row = {"method": family, "threshold": t}
            for role, _, _ in ROLES:
                v = table.loc[table["role"] == role, family].dropna()
                row[f"{role}_above_%"] = round(100 * float((v > t).mean()), 1) if len(v) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Histograms of the starting loss of noise and SAIL: memorized against "
                                                 "background samples")
    parser.add_argument("--out", default="outputs/finetune_eval",
                        help="folder of `main.py batch` (prompts.csv with the role of every caption, and the noise / "
                             "SAIL folders with their JSON logs)")
    parser.add_argument("--save-to", default=None, help="folder of the figure and tables (default: <out>/plots_loss)")
    parser.add_argument("--reduce", choices=list(REDUCE), default="max",
                        help="one number per video: max = the highest frame (what the threshold is compared with, "
                             "default), mean = the mean over the frames")
    parser.add_argument("--bins", type=int, default=40, help="bins of each histogram (shared by both roles)")
    parser.add_argument("--gsscd-threshold", type=float, default=0.4, help="GSSCD from which a video counts as copied "
                                                                          "(line in the GSSCD double plot)")
    parser.add_argument("--ofs-threshold", type=float, default=0.5, help="OFS-k above which motion counts as copied "
                                                                        "(line in the OFS double plots)")
    args = parser.parse_args()

    sheet = read_sheet(args.out)
    table = sheet[["videoid", "role"]].copy()
    thresholds = {}
    for family in FAMILIES:
        losses, thresholds[family] = read_family(args.out, family, list(table["videoid"]), args.reduce)
        table[family] = table["videoid"].map(losses or {}).astype(float)
    if table[list(FAMILIES)].isna().all().all():
        raise SystemExit(f"no noise or SAIL logs in {args.out}: run `main.py batch` with noise / sail (or a variant) first")

    print(f"\nStarting loss ({REDUCE[args.reduce]}), quantiles 0, 10, 25, 50, 75, 90, 100%:")
    for family in FAMILIES:
        for role, label, _ in ROLES:
            v = table.loc[table["role"] == role, family].dropna()
            if len(v):
                print(f"  {family:9s} {label.lower():10s} " + "  ".join(f"{q:.3f}" for q in v.quantile([0, .1, .25, .5, .75, .9, 1])))
    above = above_table(table, thresholds)
    if len(above):
        print(f"\nVideos above each threshold (= changed by the method):\n{above.to_string(index=False)}")

    metrics_path = result_file(args.out, "metrics.csv")
    columns = []
    if os.path.exists(metrics_path):
        metrics = pd.read_csv(metrics_path, dtype={"videoid": str}, keep_default_na=False, na_values=[""])
        columns = metric_columns(metrics)
        table = table.merge(metrics[["videoid"] + [c for c, _, _ in columns]], on="videoid", how="left")
    else:
        print(f"{metrics_path} is missing (`memorization_eval.py --out {args.out} metrics`): no double plots")

    save_to = args.save_to or os.path.join(args.out, "plots_loss")
    os.makedirs(save_to, exist_ok=True)
    table.to_csv(os.path.join(save_to, f"loss_histogram_{args.reduce}.csv"), index=False)
    above.to_csv(os.path.join(save_to, f"loss_thresholds_{args.reduce}.csv"), index=False)
    plt = pyplot()
    figures = {f"loss_histogram_{args.reduce}": plot(table, args.reduce, args.bins, plt)}
    line = {"gsscd": args.gsscd_threshold, "ofs": args.ofs_threshold}
    for column, title, kind in columns:
        figures[f"loss_vs_{column}_{args.reduce}"] = plot_metric(table, column, title, line[kind], args.reduce,
                                                                 args.bins, plt)
    save_figures(figures, save_to, None, plt)


if __name__ == "__main__":
    main()
