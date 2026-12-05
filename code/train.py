"""Build five experiment-balanced splits and refit the upload model on all coupons."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from features import MODES, extract
from model import apply, bases, combine, fusion_inputs, heads, train, predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUNDLE = HERE / "results.json"


def flag(value):
    if value is None or str(value).strip() == "":
        return None
    word = str(value).strip().lower()
    if word in {"true", "1", "yes"}:
        return True
    if word in {"false", "0", "no"}:
        return False
    raise ValueError(f"Unknown availability flag {value!r}")


def key(name):
    stem = re.sub(r"\.(csv|png)$", "", name, flags=re.I)
    return re.sub(r"(top|bottom)$", "", stem.lower().replace("_", "").replace(" ", ""))


def paths(group, sample, mode, recorded=None):
    if recorded:
        parts = Path(str(recorded).replace("\\", "/")).parts
        if group.name not in parts:
            raise ValueError("Workbook path does not contain the sample group")
        path = group.joinpath(*parts[parts.index(group.name) + 1:]).resolve()
        if not path.is_relative_to(group.resolve()):
            raise ValueError("Workbook path is outside the sample group")
        return [path] if path.is_file() else []
    if mode == "ddc0":
        found = sorted((group / "Laser_Welding_Spectrum" / sample).glob("*/*_ddc0.db"))
        return found[:1]  # Match the starter's earliest timestamped recording.
    folder, extension = {"image": ("Keyence_Surface_Image", "*.png"), "depth": ("Keyence_Surface_Depth_Image", "*.csv")}[mode]
    return sorted(p for p in (group / folder).glob(extension) if key(p.name) == key(sample))


def read_rows(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        for sheet in book:
            it = iter(sheet.values)
            for raw in it:
                names = [str(v).strip().lower().replace(" ", "_") for v in raw]
                if {"sample_id", "group", "split", "has_curve", *["has_" + m for m in MODES]} <= set(names):
                    strength = next((c for c in ("strength_n", "strength", "strength_data") if c in names), None)
                    if not strength:
                        raise ValueError("Strength column missing")
                    return [dict(zip(names, row), strength_value=row[names.index(strength)]) for row in it if any(v is not None for v in row)]
        raise ValueError("No worksheet contains the required sample and flag columns")
    finally:
        book.close()


def evaluate(cases):
    scores = {}
    for name in (*MODES, "fusion", "baseline"):
        actual, predicted, classes, probs = [], [], [], []
        for row in cases:
            out = row["predictions"][name]
            if row["strength"] is not None and "strength" in out:
                actual.append(row["strength"])
                predicted.append(out["strength"])
            if row["curve"] is not None and "curve" in out:
                classes.append(row["curve"])
                probs.append(out["curve"])
        stats = dict(strength_n=len(actual), curve_n=len(classes))
        if actual:
            error = np.asarray(predicted) - actual
            mse = float(np.mean(error ** 2))
            stats.update(mse=mse, rmse=math.sqrt(mse), mae=float(np.abs(error).mean()))
            if np.var(actual) > 0:
                stats["r2"] = float(1 - mse / np.var(actual))
        if classes:
            stats.update(accuracy=float(np.mean((np.array(probs) >= .5) == classes)),
                         brier=float(np.mean((np.array(probs) - classes) ** 2)))
        scores[name] = stats
    return scores


def select_penalty(rows):
    if len(rows) < 5:
        raise ValueError("Five-fold validation needs at least five training coupons")
    folds = np.array_split(np.random.default_rng(2026).permutation(len(rows)), 5)
    candidates = []
    for penalty in (1, 10, 100, 1000):
        fold_scores = []
        for fold in folds:
            held = set(fold.tolist())
            model = train([r for i, r in enumerate(rows) if i not in held], penalty, calibrate_penalty=True)
            errors = []
            for i in fold:
                row = rows[i]
                _, vector = combine(model["base"], row["inputs"])
                if vector is not None and "strength" in model["fusion"] and row["strength"] is not None:
                    predicted = apply(model["fusion"]["strength"], vector)
                    errors.append((predicted - row["strength"]) ** 2)
            fold_scores.append(dict(n=len(errors), sse=sum(errors)))
        count = sum(f["n"] for f in fold_scores)
        if count:
            candidates.append(dict(penalty=penalty, mse=sum(f["sse"] for f in fold_scores) / count,
                                   folds=fold_scores))
    if not candidates:
        raise ValueError("No validation samples have a measured and predicted strength")
    return min(candidates, key=lambda c: c["mse"])


def experiment_splits(rows):
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["group"], []).append(i)
    rng = np.random.default_rng(4992026)
    splits = [set() for _ in range(5)]
    for name, group in groups.items():
        quota = sum(rows[i]["split"] == "test" for i in group)
        if 5 * quota < len(group):
            raise ValueError(f"{name}: workbook quota {quota} cannot cover {len(group)} coupons in five splits")
        order = rng.permutation(group)
        for fold, held in enumerate(splits):
            # Walk the same shuffled group cyclically so every coupon gets a turn.
            start = fold * quota
            held.update(int(order[j % len(order)]) for j in range(start, start + quota))
    return splits


def make_baseline(training):
    baseline = {}
    for k in ("strength", "curve"):
        labels = [r[k] for r in training if r[k] is not None]
        if labels:
            baseline[k] = float(np.median(labels) if k == "strength" else np.mean(labels))
    return baseline


def fit_and_evaluate(rows):
    cases, folds = [], []
    held_vectors = [[] for _ in rows]
    for fold, held in enumerate(experiment_splits(rows), start=1):
        training = [row for i, row in enumerate(rows) if i not in held and row["inputs"]]
        penalty = select_penalty(training)["penalty"]
        fitted = train(training, penalty)
        baseline = make_baseline(training)
        fold_cases = []
        for i in sorted(held):
            row = rows[i]
            preds = predict(fitted, row["inputs"])
            vector = fusion_inputs(preds)
            if vector is not None:
                held_vectors[i].append(vector)
            preds["baseline"] = baseline if preds["fusion"] else {}
            fold_cases.append(dict(row, fold=fold, split="test", inputs=list(row["inputs"]), predictions=preds))
        folds.append(dict(fold=fold, train=len(training), test=len(held), penalty=penalty,
                          stats=evaluate(fold_cases)))
        cases.extend(fold_cases)

    # Each coupon contributes once to the final fusion fit, including repeat holdouts.
    vectors = [np.mean(v, axis=0) if v else None for v in held_vectors]
    penalties = [f["penalty"] for f in folds]
    penalty = max(sorted(set(penalties)), key=penalties.count)
    model = dict(base=bases(rows, penalty), fusion=heads(rows, vectors, penalty, targets=("curve",)))
    return dict(schema=3, model=model, penalty=penalty, folds=folds, cases=cases,
                stats=evaluate(cases), train_count=sum(bool(r["inputs"]) for r in rows))


def build(workbook):
    rows, seen = [], set()
    for raw in read_rows(workbook):
        split = str(raw["split"] or "").strip().lower()
        if split in {"", "0"}:
            continue
        if str(raw.get("test") or "").strip().lower() == "test":
            split = "test"
        if split not in {"trained", "train", "test"}:
            raise ValueError(f"Unexpected split {split}")
        group, sid = (str(raw[k]).strip() for k in ("group", "sample_id"))
        if any(Path(v).name != v or v in {"", ".", ".."} for v in (group, sid)):
            raise ValueError(f"Invalid group/sample {group}/{sid}")
        identity = group.casefold(), sid.casefold()
        if identity in seen:
            raise ValueError(f"Repeated workbook sample {group}/{sid}")
        seen.add(identity)
        value = raw["strength_value"]
        strength = None if value is None or str(value).strip().lower() in {"", "nan", "na", "n/a", "none"} else float(value)
        row = dict(group=group, sample=sid, split=split, strength=strength, curve=flag(raw["has_curve"]), inputs={}, issues=[])
        for m in MODES:
            if flag(raw["has_" + m]):
                try:
                    files = paths(ROOT / group, sid, m, raw.get(m + "_path"))
                    if len(files) != 1:
                        raise ValueError(f"{len(files)} matching files")
                    row["inputs"][m] = extract(m, files[0])
                except Exception as exc:
                    row["issues"].append(f"{m}: {exc}")
        rows.append(row)
    bundle = fit_and_evaluate(rows)
    bundle["issues"] = [(r["group"], r["sample"], r["issues"]) for r in rows if r["issues"]]
    tmp = BUNDLE.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, allow_nan=False), encoding="utf8")
    tmp.replace(BUNDLE)
    print(f"Final fit: {bundle['train_count']} coupons. Five splits: {len(bundle['cases'])} test predictions.")
    print(f"Pooled fusion RMSE: {bundle['stats']['fusion'].get('rmse')} N")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    default = HERE / "workbook.xlsx"
    parser.add_argument("workbook", nargs="?", type=Path, default=default if default.exists() else ROOT / "Laser Weld Strength Data.xlsx")
    build(parser.parse_args().workbook)

