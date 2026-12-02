"""Build all models and score every workbook test row."""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

from features import MODES, extract
from model import train, predict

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
            model = train([r for i, r in enumerate(rows) if i not in held], penalty)
            errors = []
            for i in fold:
                row = rows[i]
                predicted = predict(model, row["inputs"])["fusion"].get("strength")
                if predicted is not None and row["strength"] is not None:
                    errors.append((predicted - row["strength"]) ** 2)
            fold_scores.append(dict(n=len(errors), sse=sum(errors)))
        count = sum(f["n"] for f in fold_scores)
        if count:
            candidates.append(dict(penalty=penalty, mse=sum(f["sse"] for f in fold_scores) / count,
                                   folds=fold_scores))
    if not candidates:
        raise ValueError("No validation samples have a measured and predicted strength")
    return min(candidates, key=lambda c: c["mse"])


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
    training = [r for r in rows if r["split"] != "test" and r["inputs"]]
    cv = select_penalty(training)
    model = train(training, cv["penalty"])
    baseline = {}
    for k in ("strength", "curve"):
        labels = [r[k] for r in training if r[k] is not None]
        if labels:
            baseline[k] = float(np.median(labels) if k == "strength" else np.mean(labels))
    cases = []
    for r in rows:
        if r["split"] == "test":
            preds = predict(model, r["inputs"])
            preds["baseline"] = baseline if preds["fusion"] else {}
            cases.append(dict(r, inputs=list(r["inputs"]), predictions=preds))
    bundle = dict(model=model, cases=cases, stats=evaluate(cases), train_count=len(training),
                  issues=[(r["group"], r["sample"], r["issues"]) for r in rows if r["issues"]])
    bundle["stats"]["fusion"]["cv"] = cv
    tmp = BUNDLE.with_suffix(".tmp")
    tmp.write_text(json.dumps(bundle, allow_nan=False), encoding="utf8")
    tmp.replace(BUNDLE)
    print(f"Trained on {len(training)} samples. Evaluated {len(cases)} test rows.", flush=True)
    print(bundle["stats"]["fusion"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    default = HERE / "workbook.xlsx"
    parser.add_argument("workbook", nargs="?", type=Path, default=default if default.exists() else ROOT / "Laser Weld Strength Data.xlsx")
    build(parser.parse_args().workbook)

