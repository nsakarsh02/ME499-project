"""Run the saved upload model on matching sensor files for a whole experiment."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import MODES, extract
from model import predict
from train import BUNDLE, HERE, ROOT, flag, paths, read_rows


def spectrum_inventory(group, sample):
    """Count recording files by type without loading unselected measurements."""
    counts = Counter()
    for path in (group / "Laser_Welding_Spectrum" / sample).rglob("*"):
        if path.is_file():
            kind = path.name.lower().rsplit("_", 1)[-1]
            if not re.fullmatch(r"[a-z]+\d*\.(?:db|info)", kind):
                kind = path.suffix.lower() or "other"
            counts[kind] += 1
    return counts


def score_coupon(row, group, model):
    sample = str(row["sample_id"]).strip()
    inputs = {}
    summary = {"experiment": group.name, "sample_id": sample}
    for mode in MODES:
        if not flag(row["has_" + mode]):
            continue
        files = paths(group, sample, mode, row.get(mode + "_path"))
        if len(files) != 1:
            raise ValueError(f"{sample}: expected one selected {mode} file, found {len(files)}")
        try:
            inputs[mode] = extract(mode, files[0])
        except Exception as exc:
            raise ValueError(f"{sample}: cannot read {files[0]}: {exc}") from exc
        summary[mode + "_path"] = files[0].relative_to(ROOT).as_posix()

    recordings = spectrum_inventory(group, sample)
    if "ddc0" in inputs:
        ddc0_status = "DDC0 used"
    elif recordings["ddc0.db"]:
        ddc0_status = "DDC0 flag off"
    elif recordings["ddc0.info"]:
        ddc0_status = "DDC0 .info only"
    elif recordings:
        ddc0_status = "No DDC0 database"
    else:
        ddc0_status = "No spectrum files"
    summary.update(available_inputs="+".join(inputs), input_count=len(inputs),
                   status="predicted" if inputs else "no eligible model input",
                   ddc0_status=ddc0_status,
                   spectrum_files_present=", ".join(f"{k} ({n})" for k, n in sorted(recordings.items())))
    subsets = []
    for size in range(1, len(inputs) + 1):
        for modes in combinations(inputs, size):
            result = predict(model, {m: inputs[m] for m in modes})
            fused = result["fusion"]
            is_final = size == len(inputs)
            subsets.append({"experiment": group.name, "sample_id": sample,
                            "inputs_used": "+".join(modes), "input_count": size,
                            "is_final": is_final, "predicted_strength_N": fused["strength"],
                            "p_curve_recorded": fused.get("curve")})
            if is_final:
                summary["final_strength_N"] = fused["strength"]
                summary["p_curve_recorded"] = fused.get("curve")
                for m in modes:
                    summary[m + "_strength_N"] = result[m]["strength"]
    return summary, subsets


def write_csv(path, fields, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def plot_batch(experiment, summaries, output):
    """Show each complete-input estimate and within-coupon sensor disagreement."""
    scored = [r for r in summaries if r.get("final_strength_N") is not None]
    fig, (strength, spread) = plt.subplots(1, 2, figsize=(13, 6.5), layout="constrained")
    fig.suptitle(f"{experiment}  |  Predicted weld strength\n"
                 f"{len(scored)} of {len(summaries)} coupons with usable inputs",
                 fontsize=17, fontweight="bold")
    # The gap-variation IDs encode the nominal gap and replicate number.
    matches = [re.fullmatch(r"\d+_(\d+(?:\.\d+)?)mmGap_(\d+)", r["sample_id"], re.I)
               for r in summaries]
    positions = [(float(m[1]), int(m[2])) for m in matches if m]
    if scored and len(set(positions)) == len(summaries):
        gaps = sorted({gap for gap, _ in positions})
        replicates = sorted({rep for _, rep in positions})
        grid = np.full((len(gaps), len(replicates)), np.nan)
        for row, (gap, rep) in zip(summaries, positions):
            y, x = gaps.index(gap), replicates.index(rep)
            value = row.get("final_strength_N")
            if value is not None:
                grid[y, x] = value
            else:
                strength.text(x, y, "No estimate\n" + row["ddc0_status"],
                              ha="center", va="center", fontsize=9, color="#52595d")
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#eeeeee")
        heat = strength.imshow(grid, cmap=cmap, aspect="auto")
        for (y, x), value in np.ndenumerate(grid):
            if np.isfinite(value):
                strength.text(x, y, f"{value:,.0f}", ha="center", va="center",
                              color="white" if heat.norm(value) > .6 else "#142536")
        strength.set(xticks=range(len(replicates)), xticklabels=replicates,
                     yticks=range(len(gaps)), yticklabels=[f"{g:g}" for g in gaps],
                     xlabel="Coupon replicate", ylabel="Nominal gap (mm)")
    elif scored:
        strength.bar(range(1, len(scored) + 1), [r["final_strength_N"] for r in scored],
                     color="#216880")
        strength.set(xlabel="Scored coupon in workbook order", ylabel="Predicted strength (N)")
    else:
        strength.text(.5, .5, "No coupons with usable inputs", ha="center", transform=strength.transAxes)
        strength.set_axis_off()
    strength.set_title("Final prediction per coupon (N)", pad=12)

    differences = []
    for row in scored:
        if row["input_count"] >= 2:
            values = [row[m + "_strength_N"] for m in MODES if m + "_strength_N" in row]
            label = row["sample_id"]
            if all(matches):
                label = label.split("_", 1)[1].replace("mmGap_", " mm / #")
            differences.append((max(values) - min(values), label, row["available_inputs"]))
    if differences:
        differences.sort(reverse=True)
        bars = spread.barh(range(len(differences)), [d for d, _, _ in differences], color="#27776a")
        spread.set_yticks(range(len(differences)), [f"{s}   ({m})" for _, s, m in differences])
        spread.invert_yaxis()
        spread.bar_label(bars, fmt="%.0f", padding=4)
        spread.margins(x=.15)
        spread.grid(axis="x", alpha=.15)
        spread.set_axisbelow(True)
        spread.set_xlabel("Highest minus lowest sensor prediction (N)")
    else:
        spread.text(.5, .5, "No coupons have multiple sensors", ha="center", transform=spread.transAxes)
        spread.set_axis_off()
    spread.set_title("Sensor disagreement on the same coupon", pad=12)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


def run(experiment, workbook, output):
    rows = [r for r in read_rows(workbook) if r["group"] == experiment]
    if not rows:
        raise ValueError(f"No workbook coupons for {experiment}")
    bundle = json.loads(BUNDLE.read_text(encoding="utf-8"))
    if bundle.get("schema") != 3:
        raise ValueError("Expected the saved averaged-fusion model (schema 3)")

    summaries, subsets = [], []
    seen = set()
    for row in rows:
        sample = str(row["sample_id"]).strip().casefold()
        if sample in seen:
            raise ValueError(f"Duplicate workbook coupon: {experiment}/{sample}")
        seen.add(sample)
        summary, scores = score_coupon(row, ROOT / experiment, bundle["model"])
        summaries.append(summary)
        subsets.extend(scores)

    output.mkdir(parents=True, exist_ok=True)
    fields = ["experiment", "sample_id", "available_inputs", "input_count", "status",
              "final_strength_N", *(m + "_strength_N" for m in MODES), "p_curve_recorded",
              *(m + "_path" for m in MODES), "ddc0_status", "spectrum_files_present"]
    summary_file = output / f"{experiment}_predictions.csv"
    subset_file = output / f"{experiment}_combinations.csv"
    write_csv(summary_file, fields, summaries)
    write_csv(subset_file, ["experiment", "sample_id", "inputs_used", "input_count", "is_final",
                            "predicted_strength_N", "p_curve_recorded"], subsets)
    figure_file = output / f"{experiment}_prediction_analysis.png"
    plot_batch(experiment, summaries, figure_file)
    print(f"{len(summaries)} coupons; {sum(s['input_count'] > 0 for s in summaries)} final estimates; "
          f"{len(subsets)} sensor combinations.")
    print(summary_file)
    print(subset_file)
    print(figure_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", default="0723_GapVariation")
    parser.add_argument("--workbook", type=Path, default=ROOT / "Laser Weld Strength Data.xlsx")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    run(args.experiment, args.workbook, args.output)
