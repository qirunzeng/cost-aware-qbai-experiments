"""Summarize the frozen comparisons and generate three-method TikZ figures."""

import argparse
from collections import Counter
import csv
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from pypdf import PdfReader, PdfWriter

from fusion_search import CONFIRM_SEEDS, FIXED_SEEDS, METHODS, RUN_DIRECTORY, load_rows, pilot_rank
from figures import SERIES, compile_figure


SETTING_FIELDS = ("profile", "k", "law", "price", "factor", "flag")


def setting_key(row):
    return tuple(row[field] for field in SETTING_FIELDS)


def merge_trials(rows, expected_seeds, expected_methods, expected_settings):
    observed = {setting_key(row) for row in rows}
    if observed != expected_settings:
        raise ValueError(f"Unexpected settings {observed - expected_settings}, missing {expected_settings - observed}")
    for key, group in groupby(sorted(rows, key=setting_key), key=setting_key):
        seeds = {}
        for row in group:
            ledger_cost = int(row["q_weak"]) + row["price"] * int(row["q_strong"])
            if not math.isclose(row["cost"], ledger_cost):
                raise ValueError(f"Unreconciled query ledger at {key} and seed {row['seed']}")
            if row["method"] in {"shared", "anchor_only"}:
                stages = sum(float(row[field]) for field in ("anchor_cost", "filter_cost", "weak_cost"))
                if not math.isclose(row["cost"], stages):
                    raise ValueError(f"Unreconciled stage costs at {key} and seed {row['seed']}")
            values = seeds.setdefault(row["seed"], {})
            if row["method"] in values:
                raise ValueError(f"Duplicate trial at {key} and seed {row['seed']}")
            values[row["method"]] = row
        if any(set(trial) != set(expected_methods) for trial in seeds.values()):
            raise ValueError(f"Unpaired methods at {key}")
        for trial in seeds.values():
            if len({r["best"] for r in trial.values()}) != 1:
                raise ValueError(f"Unmatched best label at {key}")
        if set(seeds) != set(expected_seeds):
            raise ValueError(f"Expected {len(expected_seeds)} paired seeds at {key}")
        yield dict(zip(SETTING_FIELDS, key)), [seeds[seed] for seed in sorted(seeds)]


def accepted(row, method):
    return (row[f"{method}_completed"] == row["pairs"]
            and row[f"{method}_correct"] / row["pairs"] >= .95)


def summarize(key, trials):
    labels = tuple(trials[0])
    costs = {name: np.array([r[name]["cost"] for r in trials]) for name in labels}
    sampled = np.random.default_rng(90473).integers(len(trials), size=(20000, len(trials)))
    row = {**key, "pairs": len(trials)}
    for name in labels:
        row[f"{name}_mean"] = float(costs[name].mean())
        low, high = np.quantile(costs[name][sampled].mean(axis=1), (.025, .975))
        row[f"{name}_mean_low"], row[f"{name}_mean_high"] = float(low), float(high)
        row[f"{name}_correct"] = sum(r[name]["status"] == "correct" for r in trials)
        row[f"{name}_completed"] = sum(r[name]["status"] in {"correct", "wrong"} for r in trials)
    for name in labels:
        if name != "shared":
            difference = costs[name] - costs["shared"]
            row[f"{name}_minus_shared_lower"] = float(np.quantile(difference[sampled].mean(axis=1), .025))
    pure_difference = costs["strong"] - costs["weak"]
    low, high = np.quantile(pure_difference[sampled].mean(axis=1), (.025, .975))
    row["strong_minus_weak_lower"], row["strong_minus_weak_upper"] = float(low), float(high)
    row["gain"] = min(row["weak_mean"], row["strong_mean"]) / row["shared_mean"]
    eligible = all(accepted(row, method) for method in METHODS)
    row["win"] = eligible and min(row[f"{m}_minus_shared_lower"] for m in METHODS[:2]) > 0
    for name in ("anchor_cost", "filter_cost", "weak_cost", "phases", "weak_attempts"):
        row[f"shared_{name}"] = mean(float(r["shared"][name]) for r in trials)
    row["shared_reductions"] = sum(bool(r["shared"]["candidates"]) and int(r["shared"]["candidates"]) < key["k"]
                                   for r in trials)
    for name in ("shared", "original", "anchor_only"):
        if name in labels:
            sizes = Counter(int(r[name]["candidates"]) for r in trials if r[name]["candidates"])
            row[f"{name}_handoff_sizes"] = json.dumps(dict(sorted(sizes.items())))
    return row


def write_summary(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def explore_summary(rows):
    for key, group in groupby(sorted(rows, key=setting_key), key=setting_key):
        record = dict(zip(SETTING_FIELDS, key))
        group = list(group)
        for method in METHODS:
            trials = [r for r in group if r["method"] == method]
            record[f"{method}_mean"] = mean(r["cost"] for r in trials)
            record[f"{method}_trials"] = len(trials)
            record[f"{method}_correct"] = sum(r["status"] == "correct" for r in trials)
        record["gain"] = min(record["weak_mean"], record["strong_mean"]) / record["shared_mean"]
        yield record


COLORS = [
    r"\definecolor{qbaiBlue}{RGB}{31,119,180}",
    r"\definecolor{qbaiPurple}{RGB}{148,103,189}",
    r"\definecolor{qbaiOrange}{RGB}{222,105,0}",
]


def comparison_figure(rows, *, manuscript=False):
    rows = sorted(rows, key=lambda row: row["k"])
    keys = ",".join(str(row["k"]) for row in rows)
    price = ", ".join(f"{row['price']:.3g}" for row in rows)
    width = ".74" if manuscript else ".58"
    lines = [
        r"\begin{tikzpicture}", *COLORS,
        rf"\begin{{axis}}[width={width}\linewidth,height=3.7cm,scale only axis,",
        r"  xmode=log,log basis x=2,ymode=log,unbounded coords=jump,",
        rf"  xtick={{{keys}}},xlabel={{Number of arms \(K\)}},ylabel={{Modeled cost (millions)}},",
        r"  ytick={125,250,500,1000,2000,4000,8000},yticklabels={125,250,500,1000,2000,4000,8000},",
        r"  tick label style={font=\scriptsize},label style={font=\footnotesize},",
        r"  legend style={font=\scriptsize,draw=none,at={(.5,-.3)},anchor=north},legend columns=3]",
    ]
    for method, old_name, title in (("weak", "weak", "Weak"), ("strong", "strong", "Strong"),
                                    ("shared", "weak+strong", "Fusion")):
        color, mark, _ = SERIES[old_name]
        style = f"{color},thick,mark={mark},error bars/.cd,y dir=both,y explicit"
        if method == "shared":
            style = "densely dashed," + style
        points = []
        for row in rows:
            average = row[f"{method}_mean"]
            if row[f"{method}_completed"] != row["pairs"]:
                points.append(f"({row['k']},nan)")
                continue
            lower = max(0, average - row[f"{method}_mean_low"])
            upper = max(0, row[f"{method}_mean_high"] - average)
            points.append(f"({row['k']},{average/1e6:.8g}) += (0,{upper/1e6:.8g}) -= (0,{lower/1e6:.8g})")
        lines.extend([rf"\addplot[{style}] coordinates {{{' '.join(points)}}};", rf"\addlegendentry{{{title}}}"])
    lines.append(r"\end{axis}")
    if not manuscript:
        pricing = (rf"Fixed price \(c_s/c_w={rows[0]['price']:g}\)."
                   if rows[0]["law"] == "fixed5"
                   else rf"Strong prices \(c_s/c_w\) in order of \(K\) are {price}.")
        lines.extend([
            r"\node[anchor=north,font=\scriptsize,align=center] at ([yshift=-1pt]current bounding box.south)"
            rf" {{Separation instances, \(\delta=0.05\), {rows[0]['pairs']} held-out pairs per size.\\"
            rf" {pricing} Error bars show pointwise 95\% bootstrap intervals.}};",
        ])
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def cost_bars(row):
    context = {
        "theory": r"Separation instances at \(c_s/c_w=K^{1/4}\).",
        "wide": r"Four closely spaced leading arms.",
        "confirm": r"Pilot-calibrated Strong price.",
    }.get(row.get("panel"), rf"VTA factor {row['factor']:g}, {row['flag'].upper()} flags.")
    ymax = 1.28 * max(row[f"{method}_mean"] / 1e6 for method in METHODS)
    lines = [
        r"\begin{tikzpicture}", *COLORS,
        r"\begin{axis}[width=.59\linewidth,height=3.8cm,ybar,bar width=18pt,",
        r"  symbolic x coords={Weak,Strong,Fusion},xtick={Weak,Strong,Fusion},",
        rf"  enlarge x limits=.24,ymin=0,ymax={ymax:.8g},bar shift=0pt,",
        r"  ylabel={Modeled cost (millions)},tick label style={font=\scriptsize},",
        r"  label style={font=\footnotesize},nodes near coords,",
        r"  every node near coord/.append style={font=\scriptsize}]",
    ]
    for method, name, color in zip(METHODS, ("Weak", "Strong", "Fusion"), ("qbaiBlue", "qbaiPurple", "qbaiOrange")):
        if row[f"{method}_completed"] == row["pairs"]:
            lines.append(rf"\addplot[fill={color},draw={color}] coordinates {{({name},{row[f'{method}_mean']/1e6:.4g})}};")
    lines.extend([
        r"\end{axis}",
        r"\node[anchor=north,font=\scriptsize,align=center] at ([yshift=-2pt]current bounding box.south)"
        rf" {{\(K={row['k']}\), \(c_s/c_w={row['price']:.3g}\). {context}\\"
        rf" {row['pairs']} held-out pairs. Appendix H cost model.}};",
        r"\end{tikzpicture}",
    ])
    return "\n".join(lines) + "\n"


def export(path, text):
    tex, pdf = path.with_suffix(".tex"), path.with_suffix(".pdf")
    tex.write_text(text, encoding="utf-8")
    compile_figure(tex, pdf)
    return pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RUN_DIRECTORY)
    parser.add_argument("--manuscript", type=Path)
    args = parser.parse_args()
    path = args.input
    selection = json.loads((path / "selection.json").read_text())
    primary = selection["primary"]

    def read(name, seeds, settings, methods=METHODS):
        return [dict(summarize(k, r), panel=name)
                for k, r in merge_trials(list(load_rows(path / f"{name}.csv")), seeds, methods, settings)]

    confirmation = read(
        "confirm", CONFIRM_SEEDS,
        {setting_key(dict(row, factor=1, flag="linear")) for row in selection["confirmed_settings"]},
        (*METHODS, "original", "anchor_only"),
    )
    sensitivities = read("sensitivity", CONFIRM_SEEDS[:16], {
        setting_key(dict(primary, factor=factor, flag=flag))
        for factor, flag in ((.5, "linear"), (2, "linear"), (1, "gae"))
    })
    theory = read("theory", CONFIRM_SEEDS, {("separation", 2**16, "quarter", 16, 1, "linear")})
    fixed = read("fixed", FIXED_SEEDS, {("separation", 2**e, "fixed5", 5, 1, "linear") for e in (16, 17, 18)})
    exploratory = [r for file in ("pilot", "extend") for r in load_rows(path / f"{file}.csv")]
    wide_pilot = [r for r in exploratory if r["profile"] == "scaled_wide"]
    wide_setting = setting_key(dict(pilot_rank(wide_pilot)[0], factor=1, flag="linear"))
    wide = read("wide", FIXED_SEEDS, {wide_setting})
    main_result = next(r for r in confirmation if all(r[k] == primary[k] for k in ("profile", "law", "k", "price")))
    write_summary(path / "exploratory_summary.csv", list(explore_summary(exploratory)))
    write_summary(path / "confirmation_summary.csv", confirmation + fixed + wide + theory + sensitivities)
    if args.manuscript:
        if not main_result["win"] or not accepted(main_result, "original") or main_result["original_minus_shared_lower"] <= 0:
            raise ValueError("The primary held-out result did not pass the manuscript acceptance rule")
        args.manuscript.write_text(comparison_figure(confirmation, manuscript=True), encoding="utf-8")
    charts = [
        ("Confirmed comparison", export(path / "confirmed", comparison_figure(confirmation))),
        ("Fixed-price crossover", export(path / "fixed_price", comparison_figure(fixed))),
        ("Four leading arms", export(path / "four_leading", cost_bars(wide[0]))),
        ("Exact separation price", export(path / "separation_quarter", cost_bars(theory[0]))),
    ]
    for row in sensitivities:
        factor = f"{row['factor']:g}"
        name = f"{row['flag']}_{factor.replace('.', 'p')}"
        label = f"Sensitivity: {row['flag'].upper()} flags, VTA factor {factor}"
        charts.append((label, export(path / f"sensitivity_{name}", cost_bars(row))))
    for row in sorted(confirmation, key=lambda row: row["k"]):
        k = row["k"]
        charts.append((f"Calibrated price at K = {k:,}", export(path / f"confirmed_{k}", cost_bars(row))))
    writer = PdfWriter()
    writer.page_mode = "/UseOutlines"
    for i, (label, chart) in enumerate(charts):
        writer.add_page(PdfReader(chart).pages[0])
        writer.add_outline_item(label, i)
    with (path / "fusion_comparison.pdf").open("wb") as output:
        writer.write(output)
    print(json.dumps(main_result, indent=2))


if __name__ == "__main__":
    main()
