"""Create presentation figures for the weld-strength project using saved held-out results.

The figures use the updated fusion rule, which averages available sensor strength
predictions. They are generated as files and do not change the web application.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SENSORS = ("depth", "image", "ddc0")
COLORS = {"depth": "#1565c0", "image": "#e07a16", "ddc0": "#7b3294",
          "fusion": "#006569", "sensor_average": "#4d4d4d"}


def load_cases(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    records = []
    for case in data["cases"]:
        predictions = case["predictions"]
        records.append({
            "fold": case["fold"],
            "experiment": case["group"],
            "coupon": case["sample"],
            "measured": case["strength"],
            "curve_actual": case["curve"],
            "curve_probability": predictions["fusion"].get("curve"),
            "inputs": "+".join(case["inputs"]) if case["inputs"] else "none",
            **{m: predictions[m].get("strength") for m in SENSORS},
            "fusion": predictions["fusion"].get("strength"),
        })
    frame = pd.DataFrame(records)
    frame["sensor_average"] = frame[list(SENSORS)].mean(axis=1)
    return data, frame


def metrics(frame, model):
    scored = frame.dropna(subset=[model])
    error = scored[model] - scored.measured
    return {
        "cases": len(scored),
        "mae_N": float(error.abs().mean()),
        "rmse_N": float(np.sqrt(np.mean(error ** 2))),
        "bias_N": float(error.mean()),
        "r2": float(1 - np.mean(error ** 2) / np.var(scored.measured)),
        "within_10_percent": float(np.mean(error.abs() <= .10 * scored.measured.abs())),
    }


def bootstrap_interval(frame, model, repetitions=2000, seed=499):
    scored = frame.dropna(subset=[model])
    error = (scored[model] - scored.measured).to_numpy()
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(error), size=(repetitions, len(error)))
    sample = error[indices]
    mae = np.abs(sample).mean(axis=1)
    rmse = np.sqrt((sample ** 2).mean(axis=1))
    mae_low, mae_high = np.percentile(mae, [2.5, 97.5])
    rmse_low, rmse_high = np.percentile(rmse, [2.5, 97.5])
    return {"mae_95_low_N": mae_low, "mae_95_high_N": mae_high,
            "rmse_95_low_N": rmse_low, "rmse_95_high_N": rmse_high}


def save_metrics(frame, output):
    rows = []
    for model in (*SENSORS, "sensor_average", "fusion"):
        rows.append({"model": model, **metrics(frame, model), **bootstrap_interval(frame, model)})
    for fold in range(1, 6):
        subset = frame[frame.fold == fold]
        rows.append({"model": "fusion", "fold": fold, **metrics(subset, "fusion"),
                     **bootstrap_interval(subset, "fusion")})
    pd.DataFrame(rows).to_csv(output / "course_strength_metrics.csv", index=False)


def parity_limits(measured, predicted):
    low = min(np.nanmin(measured), np.nanmin(predicted))
    high = max(np.nanmax(measured), np.nanmax(predicted))
    return low - .05 * (high - low), high + .05 * (high - low)


def strength_dashboard(frame, output):
    teal, orange = COLORS["fusion"], "#c65b28"
    measured = frame.measured.to_numpy()
    predicted = frame.fusion.to_numpy()
    error = predicted - measured
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    fig.suptitle("Laser weld strength quality analysis", fontsize=17, fontweight="bold")

    ax = axes[0, 0]
    ax.hist(measured, bins=16, color="#8eb7b3", edgecolor="white")
    ax.axvline(measured.mean(), color=teal, lw=2, label=f"Mean {measured.mean():.0f} N")
    ax.axvline(np.median(measured), color=orange, lw=2, ls="--",
               label=f"Median {np.median(measured):.0f} N")
    ax.set(title="Measured strength distribution", xlabel="Measured strength (N)",
           ylabel="Held-out coupon appearances")
    ax.legend()

    ax = axes[0, 1]
    order = frame.groupby("experiment").measured.median().sort_values().index
    groups = [frame.loc[frame.experiment == name, "measured"] for name in order]
    ax.boxplot(groups, orientation="horizontal",
               tick_labels=[str(name).replace("_", " ") for name in order],
               patch_artist=True, boxprops={"facecolor": "#dce9e4"},
               medianprops={"color": teal, "lw": 2})
    ax.set(title="Measured strength by experiment", xlabel="Measured strength (N)")
    ax.tick_params(axis="y", labelsize=7)

    ax = axes[1, 0]
    low, high = parity_limits(measured, predicted)
    line = np.array([low, high])
    ax.plot(line, line, color="#444444", ls="--", lw=1.5, label="Perfect agreement")
    ax.plot(line, 1.1 * line, color="#c65b28", ls=":", lw=1, label="±10% band")
    ax.plot(line, .9 * line, color="#c65b28", ls=":", lw=1)
    for fold, group in frame.groupby("fold"):
        ax.scatter(group.measured, group.fusion, s=18, alpha=.6, label=f"Split {fold}")
    ax.set(xlim=(low, high), ylim=(low, high), aspect="equal",
           title="Measured versus predicted strength",
           xlabel="Measured strength (N)", ylabel="Fusion prediction (N)")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1, 1]
    ax.axhline(0, color="#444444", ls="--", lw=1.5)
    ax.scatter(measured, error, s=18, alpha=.55, color=orange)
    ax.set(title="Residual analysis", xlabel="Measured strength (N)",
           ylabel="Prediction error (N)")
    ax.text(.03, .95, f"Bias = {error.mean():+.1f} N\nMAE = {abs(error).mean():.1f} N",
            transform=ax.transAxes, va="top",
            bbox={"facecolor": "white", "alpha": .8, "edgecolor": "#cccccc"})
    for ax in axes.ravel():
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(output / "course_strength_dashboard.png", dpi=180)
    plt.close(fig)


def validation_dashboard(frame, output):
    records = []
    for fold in range(1, 6):
        values = metrics(frame[frame.fold == fold], "fusion")
        records.append([fold, values["rmse_N"], values["mae_N"], values["r2"],
                        values["within_10_percent"] * 100])
    values = np.asarray(records)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle("Five experiment-balanced test splits",
                 fontsize=16, fontweight="bold")
    specs = [(1, "RMSE (N)", "lower is better"), (2, "MAE (N)", "lower is better"),
             (3, "R²", "higher is better"), (4, "Within ±10% (%)", "higher is better")]
    for ax, (column, title, note) in zip(axes.ravel(), specs):
        ax.bar(values[:, 0], values[:, column], color=COLORS["fusion"])
        ax.set(title=title, xlabel="Split", ylabel=note, xticks=values[:, 0])
        ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "course_validation_dashboard.png", dpi=180)
    plt.close(fig)


def classifier_confusion(frame, output):
    subset = frame.dropna(subset=["curve_actual", "curve_probability"])
    actual = subset.curve_actual.astype(bool).to_numpy()
    predicted = subset.curve_probability.to_numpy() >= .5
    matrix = np.array([[(~actual & ~predicted).sum(), (~actual & predicted).sum()],
                       [(actual & ~predicted).sum(), (actual & predicted).sum()]])
    fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    image = ax.imshow(matrix, cmap="GnBu")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center", fontsize=18)
    ax.set(xticks=[0, 1], xticklabels=["No curve", "Curve"],
           yticks=[0, 1], yticklabels=["No curve", "Curve"],
           xlabel="Predicted class", ylabel="Measured class",
           title="Curve-availability confusion matrix")
    fig.colorbar(image, ax=ax, label="Coupon appearances")
    fig.savefig(output / "course_curve_confusion_matrix.png", dpi=180)
    plt.close(fig)
    return matrix


def sensor_comparison(frame, output):
    models = (*SENSORS, "sensor_average", "fusion")
    values = [(m, metrics(frame, m)["mae_N"], metrics(frame, m)["rmse_N"]) for m in models]
    table = pd.DataFrame(values, columns=["model", "mae", "rmse"])
    x = np.arange(len(table))
    width = .36
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.bar(x - width / 2, table.mae, width, label="MAE", color="#8eb7b3")
    ax.bar(x + width / 2, table.rmse, width, label="RMSE", color="#c65b28")
    ax.set(title="Sensor model comparison on held-out predictions",
           xlabel="Model", ylabel="Error (N)", xticks=x,
           xticklabels=[m.replace("_", " ").title() for m in table.model])
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "course_sensor_comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    _, frame = load_cases(args.results)
    strength_cases = frame.dropna(subset=["measured", "fusion"])
    strength_dashboard(strength_cases, args.output)
    validation_dashboard(strength_cases, args.output)
    classifier_confusion(frame, args.output)
    sensor_comparison(strength_cases, args.output)
    save_metrics(strength_cases, args.output)
    print("Created course_strength_dashboard.png")
    print("Created course_validation_dashboard.png")
    print("Created course_curve_confusion_matrix.png")
    print("Created course_sensor_comparison.png")
    print("Created course_strength_metrics.csv")
