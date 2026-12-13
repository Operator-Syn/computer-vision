"""Build the results tables of the progress report from the saved run records, and nothing else.

Every figure printed here is read from runs/. Run it from the repository root: python scripts/results_tables.py .
"""

# ruff: noqa: E501  (every table row and summary line is one long line by design, so it can be pasted into a document)
from __future__ import annotations

import collections
import glob
import json
import math
import os
import re
import statistics as st
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}


def read_json(path: str) -> dict:
    with open(path) as handle:
        return json.load(handle)


def load(path: str) -> dict:
    with open(os.path.join(ROOT, path)) as handle:
        return json.load(handle)


def per_fold(cv: dict) -> dict[int, float]:
    by: dict[int, list[float]] = collections.defaultdict(list)
    for run in cv["runs"]:
        by[run["fold"]].append(run["accuracy"])
    return {fold: st.mean(values) for fold, values in by.items()}


def interval(diffs: list[float]) -> tuple[float, float, float]:
    mean = st.mean(diffs)
    half = T975[len(diffs) - 1] * st.stdev(diffs) / math.sqrt(len(diffs))
    return mean, mean - half, mean + half


def pretty(name: str) -> str:
    epochs, depth, *rest = name.replace("cv-x-", "").split("-")
    dose = rest[-1]
    optimiser = "-".join(rest[:-1])
    label = {"adam-7e5": "Adam 7e-5", "adam-1e4": "Adam 1e-4", "adafactor-1e2": "Adafactor 1e-2"}[optimiser]
    return f"{epochs[1:]} | {depth[1:]} | {label} | {dose}"


def grid_table() -> str:
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "runs/crossed-grid/cv-*/cv.json"))):
        cv = read_json(path)
        rows.append((cv["accuracy_mean"], cv["accuracy_std"], os.path.basename(os.path.dirname(path))))
    rows.sort(reverse=True)
    anchor = next(mean for mean, _, name in rows if name == "cv-x-e10-u4-adam-7e5-full")
    lines = [
        "| Rank | Stage-2 epochs | Blocks open | Optimiser and rate | Dose | Mean accuracy | Sd over runs | vs inherited |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for rank, (mean, sd, name) in enumerate(rows, 1):
        gap = "anchor" if mean == anchor else f"{(mean - anchor) * 100:+.2f}"
        parts = pretty(name).split(" | ")
        lines.append(f"| {rank} | {parts[0]} | {parts[1]} | {parts[2]} | {parts[3]} | {mean:.4f} | {sd:.4f} | {gap} |")
    return "\n".join(lines)


def confirm_table() -> str:
    arms = [
        ("conf-anchor", "Inherited recipe (10 epochs, 4 blocks, Adam 7e-5, full dose)"),
        ("conf-e20-u8-adam-1e4", "20 epochs, 8 blocks, Adam 1e-4, full dose"),
        ("conf-e20-u8-adam-7e5", "20 epochs, 8 blocks, Adam 7e-5, full dose"),
        ("conf-e20-u8-adafactor-half", "20 epochs, 8 blocks, Adafactor 1e-2, half dose"),
    ]
    base = per_fold(load("runs/confirm-crossed/cv-conf-anchor/cv.json"))
    lines = [
        "| Arm | Mean accuracy | Gain over the inherited recipe | 95% interval | Folds ahead |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, label in arms:
        cv = load(f"runs/confirm-crossed/cv-{key}/cv.json")
        folds = per_fold(cv)
        if key == "conf-anchor":
            lines.append(f"| {label} | {cv['accuracy_mean']:.4f} | anchor | | |")
            continue
        diffs = [folds[f] - base[f] for f in sorted(base)]
        mean, low, high = interval(diffs)
        ahead = sum(d > 0 for d in diffs)
        lines.append(
            f"| {label} | {cv['accuracy_mean']:.4f} | {mean * 100:+.2f} | [{low * 100:+.2f}, {high * 100:+.2f}] | {ahead}/5 |"
        )
    return "\n".join(lines)


def descriptor_table() -> str:
    names = [
        ("raw_iou", "Raw pixel IoU"),
        ("aligned_iou", "Centroid-aligned, scale-normalised IoU"),
        ("turning_dtw", "Turning-angle signature with DTW"),
        ("hu", "Hu moments (`cv2.matchShapes` formula)"),
    ]
    lines = [
        "| Descriptor | Accuracy (mean over 5 folds) | Sd over folds | Macro-F1 | Pooled accuracy, 95% interval |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, label in names:
        cv = load(f"runs/descriptors/cv-{key}/cv.json")
        low, high = cv["pooled_interval"]
        lines.append(
            f"| {label} | {cv['accuracy_mean']:.4f} | {cv['accuracy_std']:.4f} | {cv['macro_f1_mean']:.4f} | {cv['pooled_accuracy']:.4f} [{low:.4f}, {high:.4f}] |"
        )
    return "\n".join(lines)


def paired_table() -> str:
    arms = [("conf-anchor", "inherited recipe"), ("conf-e20-u8-adam-1e4", "final recipe")]
    names = [
        ("raw_iou", "raw IoU"),
        ("aligned_iou", "aligned IoU"),
        ("turning_dtw", "turning-angle DTW"),
        ("hu", "Hu moments"),
    ]
    lines = [
        "| Network | Descriptor | Network accuracy | Descriptor accuracy | Network ahead by | 95% interval | Folds ahead |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, label in arms:
        net = load(f"runs/confirm-crossed/cv-{key}/cv.json")
        nf = per_fold(net)
        for dkey, dlabel in names:
            des = load(f"runs/descriptors/cv-{dkey}/cv.json")
            df = per_fold(des)
            diffs = [nf[f] - df[f] for f in sorted(nf)]
            mean, low, high = interval(diffs)
            lines.append(
                f"| {label} | {dlabel} | {net['accuracy_mean']:.4f} | {des['accuracy_mean']:.4f} | {mean * 100:+.2f} | [{low * 100:+.2f}, {high * 100:+.2f}] | {sum(d > 0 for d in diffs)}/5 |"
            )
    return "\n".join(lines)


def adaptation_table() -> str:
    cnn_a = load("runs/adaptation/cnn-a-lr1e-5-u1-test/curve.json")
    cnn_b = load("runs/adaptation/cnn-b-lr1e-4-u8-test/curve.json")
    des = load("runs/adaptation/descriptors-test/curve.json")
    ns = cnn_a["settings"]["n_values"]

    def row(label, summary):
        by = {r["n"]: r for r in summary}
        return f"| {label} | " + " | ".join(f"{by[n]['accuracy_mean']:.4f}" for n in ns) + " |"

    lines = ["| Method | " + " | ".join(f"N={n}" for n in ns) + " |", "| --- |" + " --- |" * len(ns)]
    lines.append(row("Network, recipe A (rate 1e-5, 1 block)", cnn_a["methods"][0]["summary"]))
    lines.append(row("Network, recipe B (rate 1e-4, 8 blocks)", cnn_b["methods"][0]["summary"]))
    for method in des["methods"]:
        label = {
            "raw_iou": "Raw pixel IoU",
            "aligned_iou": "Aligned IoU",
            "hu": "Hu moments",
            "turning_dtw": "Turning-angle DTW",
        }[method["method"]]
        lines.append(row(label, method["summary"]))
    spread = ["| Spread over draws (sd) | " + " | ".join(f"N={n}" for n in ns) + " |", "| --- |" + " --- |" * len(ns)]
    for label, summary in (
        ("Network, recipe A", cnn_a["methods"][0]["summary"]),
        ("Network, recipe B", cnn_b["methods"][0]["summary"]),
    ):
        by = {r["n"]: r for r in summary}
        spread.append(f"| {label} | " + " | ".join(f"{by[n]['accuracy_std']:.3f}" for n in ns) + " |")
    return "\n".join(lines) + "\n\n" + "\n".join(spread)


def selection_table() -> str:
    rows = []
    for folder in ("runs/adaptation-select", "runs/adaptation-select2"):
        for path in glob.glob(os.path.join(ROOT, folder, "*/curve.json")):
            curve = read_json(path)
            by = {r["n"]: r["accuracy_mean"] for r in curve["methods"][0]["summary"]}
            rows.append((st.mean(by.values()), os.path.basename(os.path.dirname(path)), by))
    rows.sort(reverse=True)
    lines = ["| Recipe (rate, epochs, blocks) | Mean over N | N=10 | N=40 | N=160 |", "| --- | --- | --- | --- | --- |"]
    for mean, name, by in rows:
        match = re.fullmatch(r"lr(.+)-e(\d+)-u(\d+)", name)
        assert match, name
        lr, ep, blocks = match.groups()
        lines.append(f"| {lr}, {ep}, {blocks} | {mean:.4f} | {by[10]:.4f} | {by[40]:.4f} | {by[160]:.4f} |")
    return "\n".join(lines)


def base_model() -> str:
    run = load("runs/single-split/final/run.json")
    test = run["test"]
    frames = sum(sum(row) for row in test["confusion_matrix"])
    return f"accuracy {test['accuracy']:.4f}, macro-F1 {test['macro_f1']:.4f}, {frames} frames, validation {run['selection']['best_val_accuracy']:.3f}"


def facts() -> str:
    out = []
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, "runs/crossed-grid/cv-*/cv.json"))):
        name = os.path.basename(os.path.dirname(path)).replace("cv-x-", "").split("-")
        rows.append(
            {
                "e": name[0],
                "u": name[1],
                "opt": "-".join(name[2:-1]),
                "dose": name[-1],
                "acc": read_json(path)["accuracy_mean"],
            }
        )
    by = {(r["e"], r["u"], r["opt"], r["dose"]): r["acc"] for r in rows}
    d = [by[("e20", u, o, ds)] - by[("e10", u, o, ds)] for (e, u, o, ds) in by if e == "e10"]
    out.append(
        f"epochs 20 vs 10 paired: mean {st.mean(d) * 100:+.2f} min {min(d) * 100:+.2f} max {max(d) * 100:+.2f} positive {sum(x > 0 for x in d)}/{len(d)}"
    )
    d = [by[(e, "u8", o, ds)] - by[(e, "u4", o, ds)] for (e, u, o, ds) in by if u == "u4"]
    out.append(f"blocks 8 vs 4 paired: mean {st.mean(d) * 100:+.2f} positive {sum(x > 0 for x in d)}/{len(d)}")
    for field in ("opt", "dose"):
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r[field]].append(r["acc"])
        out.append(
            f"mean by {field}: "
            + ", ".join(f"{k} {st.mean(v) * 100:.2f} (n={len(v)})" for k, v in sorted(groups.items()))
        )
    accs = sorted((r["acc"] for r in rows), reverse=True)
    out.append(
        f"grid top {accs[0]:.4f} bottom {accs[-1]:.4f} spread {(accs[0] - accs[-1]) * 100:.2f}; top eight within {(accs[0] - accs[7]) * 100:.2f}"
    )
    a = load("runs/adaptation/cnn-a-lr1e-5-u1-test/curve.json")["methods"][0]["summary"]
    b = load("runs/adaptation/cnn-b-lr1e-4-u8-test/curve.json")["methods"][0]["summary"]
    ra = {r["n"]: r["accuracy_mean"] for r in a}
    rb = {r["n"]: r["accuracy_mean"] for r in b}
    sb = {r["n"]: r["accuracy_std"] for r in b}
    out.append(
        f"A: N80 {(ra[80] - ra[0]) * 100:+.2f} N320 {(ra[320] - ra[0]) * 100:+.2f} N527 {(ra[527] - ra[0]) * 100:+.2f}"
    )
    out.append(
        f"B: N5 {(rb[5] - rb[0]) * 100:+.2f} (sd {sb[5]:.3f}) N10 {(rb[10] - rb[0]) * 100:+.2f} N160 {(rb[160] - rb[0]) * 100:+.2f} best {max(v for n, v in rb.items() if n)}"
    )
    des = load("runs/adaptation/descriptors-test/curve.json")
    for m in des["methods"]:
        r = {x["n"]: x["accuracy_mean"] for x in m["summary"]}
        out.append(f"{m['method']}: N0 {r[0]:.4f} N527 {r[527]:.4f} change {(r[527] - r[0]) * 100:+.2f}")
    return "\n".join(out)


if __name__ == "__main__":
    sections = [
        ("GRID", grid_table),
        ("CONFIRM", confirm_table),
        ("DESCRIPTORS", descriptor_table),
        ("PAIRED", paired_table),
        ("ADAPTATION", adaptation_table),
        ("SELECTION", selection_table),
        ("BASE", base_model),
        ("FACTS", facts),
    ]
    for title, fn in sections:
        print(f"##{title}")
        print(fn())
        print()
