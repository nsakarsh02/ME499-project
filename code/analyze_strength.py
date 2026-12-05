"""Plot held-out weld strength predictions and compare models on matched cases."""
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


def read_predictions(path, fold):
    records = []
    for case in json.loads(path.read_text(encoding="utf-8"))["cases"]:
        if fold is not None and case["fold"] != fold:
            continue
        estimates = case["predictions"]
        record = {m: estimates[m].get("strength") for m in (*SENSORS, "fusion", "baseline")}
        record.update(fold=case["fold"], experiment=case["group"], coupon=case["sample"],
                      measured=case["strength"], has_curve=case["curve"],
                      curve_probability=estimates["fusion"].get("curve"))
        records.append(record)
    if not records:
        raise ValueError("No held-out predictions for the selected split")
    frame = pd.DataFrame(records)
    frame["sensor_average"] = frame[list(SENSORS)].mean(axis=1)
    return frame


def paired_comparison(frame):
    rows = []
    for model in (*SENSORS, "sensor_average", "baseline"):
        paired = frame.dropna(subset=[model, "fusion", "measured"])
        if paired.empty:
            continue
        error = paired[model] - paired.measured
        fusion_error = paired.fusion - paired.measured
        rows.append({"Model": model, "Cases": len(paired), "MAE (N)": error.abs().mean(),
                     "Fusion MAE (N)": fusion_error.abs().mean(), "RMSE (N)": np.sqrt((error**2).mean()),
                     "Fusion RMSE (N)": np.sqrt((fusion_error**2).mean()),
                     "Closer than fusion": (error.abs() < fusion_error.abs()).sum()})
    return pd.DataFrame(rows)


def regression_metrics(frame, model, tolerance=0.10):
    scored = frame.dropna(subset=[model, "measured"])
    error = scored[model].to_numpy() - scored.measured.to_numpy()
    measured = scored.measured.to_numpy()
    return {
        "cases": len(scored),
        "mae_N": float(np.abs(error).mean()),
        "rmse_N": float(np.sqrt(np.mean(error ** 2))),
        "bias_N": float(error.mean()),
        "r2": float(1 - np.mean(error ** 2) / np.var(measured)) if np.var(measured) else None,
        "within_tolerance": float(np.mean(np.abs(error) <= tolerance * np.abs(measured))),
    }


def bootstrap_intervals(frame, model, repetitions=2000, seed=499):
    scored = frame.dropna(subset=[model, "measured"])
    error = scored[model].to_numpy() - scored.measured.to_numpy()
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(error), size=(repetitions, len(error)))
    boot = error[samples]
    mae = np.abs(boot).mean(axis=1)
    rmse = np.sqrt((boot ** 2).mean(axis=1))
    return {
        "mae_95_percent_interval_N": np.percentile(mae, [2.5, 97.5]).round(2).tolist(),
        "rmse_95_percent_interval_N": np.percentile(rmse, [2.5, 97.5]).round(2).tolist(),
    }


def plot_confusion_matrix(frame, output):
    scored = frame.dropna(subset=["has_curve", "curve_probability"])
    actual = scored["has_curve"].astype(bool).to_numpy()
    probability = scored["curve_probability"].to_numpy()
    predicted = probability >= 0.5
    matrix = np.array([[(~actual & ~predicted).sum(), (~actual & predicted).sum()],
                       [(actual & ~predicted).sum(), (actual & predicted).sum()]])
    fig, ax = plt.subplots(figsize=(6.5, 5.5), layout="constrained")
    image = ax.imshow(matrix, cmap="GnBu")
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, str(value), ha="center", va="center", fontsize=18)
    ax.set(xticks=[0, 1], xticklabels=["No curve", "Curve"],
           yticks=[0, 1], yticklabels=["No curve", "Curve"],
           xlabel="Predicted curve availability", ylabel="Measured curve availability",
           title="Curve-availability confusion matrix")
    fig.colorbar(image, ax=ax, label="Held-out coupon appearances")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return matrix


def plot_fold_summary(data, output):
    records = []
    for fold in data["folds"]:
        cases = [case for case in data["cases"] if case["fold"] == fold["fold"]]
        frame = pd.DataFrame({
            "measured": [case["strength"] for case in cases],
            "prediction": [case["predictions"]["fusion"].get("strength") for case in cases],
        }).dropna()
        error = frame.prediction - frame.measured
        records.append((fold["fold"], np.sqrt(np.mean(error ** 2)), np.abs(error).mean(),
                        1 - np.mean(error ** 2) / np.var(frame.measured),
                        np.mean(np.abs(error) <= .1 * np.abs(frame.measured))))
    values = np.asarray(records)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    labels = values[:, 0].astype(int)
    for ax, col, title, ylabel in zip(axes.flat, [1, 2, 3, 4],
                                      ["RMSE by split", "MAE by split", "R² by split", "Within ±10% by split"],
                                      ["RMSE (N)", "MAE (N)", "R²", "Fraction correct"]):
        ax.bar(labels, values[:, col], color="#006569")
        ax.set(title=title, xlabel="Split", ylabel=ylabel, xticks=labels)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Fusion performance across five experiment-balanced splits",
                 fontsize=14, fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_predictions(frame, model, fold, output):
    cases = frame.dropna(subset=[model, "measured"]).sort_values(["measured", "experiment", "coupon", "fold"])
    if cases.empty:
        raise ValueError(f"No scored cases for {model}")
    measured = cases.measured.to_numpy()
    predicted = cases[model].to_numpy()
    error = predicted - measured
    index = np.arange(1, len(cases) + 1)
    teal, orange = "#006569", "#b54f18"
    fig = plt.figure(figsize=(12, 8.5), layout="constrained")
    axes = fig.subplot_mosaic([["line", "line"], ["parity", "residual"]])
    unique = len(cases[["experiment", "coupon"]].drop_duplicates())
    selection = "Five test splits pooled" if fold is None else f"Test split {fold}"
    fig.suptitle(f"Held-out weld strength | {model.replace('_', ' ').title()}\n"
                 f"{selection}  ·  {len(cases)} predictions  ·  {unique} coupons",
                 fontsize=15, fontweight="bold")
    ax = axes["line"]
    ax.plot(index, predicted, color=orange, lw=0.8, marker=".", ms=3, label="Predicted")
    ax.plot(index, measured, color=teal, lw=2.5, label="Measured")
    ax.set(xlabel="Held-out predictions ordered by measured strength (weakest to strongest)",
           ylabel="Strength (N)")
    ax.legend()
    ax = axes["parity"]
    limits = [min(measured.min(), predicted.min()) - 30, max(measured.max(), predicted.max()) + 30]
    ax.plot(limits, limits, ls="--", color="#53595c", label="Exact agreement")
    ax.scatter(measured, predicted, c=teal, alpha=.6, s=20)
    ax.set(xlim=limits, ylim=limits, xlabel="Measured strength (N)", ylabel="Predicted strength (N)",
           title="Agreement with tensile measurements", aspect="equal")
    ax.legend()
    ax = axes["residual"]
    ax.axhline(0, color="#53595c", ls="--")
    ax.scatter(measured, error, c=orange, alpha=.6, s=20)
    ax.set(xlabel="Measured strength (N)", ylabel="Predicted minus measured (N)",
           title="Positive error means overprediction")
    for ax in axes.values():
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"{model}: MAE {np.abs(error).mean():.2f} N, RMSE {np.mean(error**2)**.5:.2f} N, "
          f"mean signed error {error.mean():+.2f} N")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--model", choices=("fusion", *SENSORS, "sensor_average", "baseline"), default="fusion")
    parser.add_argument("--fold", type=int, choices=range(1, 6), help="Show one split (default: all five)")
    args = parser.parse_args()
    raw = json.loads(args.results.read_text(encoding="utf-8"))
    data = read_predictions(args.results, args.fold)
    suffix = f"split_{args.fold}" if args.fold else "all_splits"
    output = HERE / f"measured_vs_predicted_{args.model}_{suffix}.png"
    plot_predictions(data, args.model, args.fold, output)
    print(paired_comparison(data).round(2).to_string(index=False))
    metrics = regression_metrics(data, args.model)
    metrics.update(bootstrap_intervals(data, args.model))
    print("Regression metrics:", json.dumps(metrics))
    if args.fold is None:
        confusion = HERE / "curve_confusion_matrix.png"
        matrix = plot_confusion_matrix(data, confusion)
        fold_plot = HERE / "fusion_split_metrics.png"
        plot_fold_summary(raw, fold_plot)
        print("Curve confusion matrix:")
        print(matrix)
        print(f"Created {confusion}")
        print(f"Created {fold_plot}")
    print(output)
