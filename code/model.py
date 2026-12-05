"""Regularized base models and out-of-fold fusion. Artifacts are plain JSON."""
import numpy as np
from features import MODES


def fit_head(x, y, binary, strength_penalty):
    x, y = np.asarray(x, float), np.asarray(y, float)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1
    design = np.column_stack([np.ones(len(x)), (x - center) / scale])
    penalty = (10 if binary else strength_penalty) * np.eye(design.shape[1])
    penalty[0, 0] = 1e-6
    if binary:
        coef = np.zeros(design.shape[1])
        for _ in range(40):
            prob = sigmoid(design @ coef)
            hessian = design.T @ ((prob * (1 - prob))[:, None] * design) + penalty
            step = np.linalg.solve(hessian, design.T @ (prob - y) + penalty @ coef)
            coef -= step
            if np.max(np.abs(step)) < 1e-6:
                break
    else:
        coef = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return dict(center=center.tolist(), scale=scale.tolist(), coef=coef.tolist(), binary=binary)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def apply(head, x):
    z = (np.asarray(x) - head["center"]) / head["scale"]
    score = head["coef"][0] + z @ head["coef"][1:]
    return float(sigmoid(score) if head["binary"] else score)


def heads(rows, inputs, strength_penalty, targets=("curve", "strength")):
    result = {}
    for target in targets:
        pairs = [(x, r[target]) for x, r in zip(inputs, rows) if x is not None and r[target] is not None]
        if pairs:
            x, y = zip(*pairs)
            result[target] = fit_head(x, y, target == "curve", strength_penalty)
    return result


def bases(rows, strength_penalty):
    return {m: heads(rows, [r["inputs"].get(m) for r in rows], strength_penalty) for m in MODES}


def combine(models, inputs):
    detail = {mode: {k: apply(h, inputs[mode]) for k, h in models[mode].items()} if mode in inputs else {}
              for mode in MODES}
    return detail, fusion_inputs(detail)


def fusion_inputs(detail):
    vector = []
    for mode in MODES:
        preds = detail[mode]
        for target in ("curve", "strength"):
            vector.extend([preds.get(target, 0), int(target in preds)])
    return vector if any(detail[m] for m in MODES) else None


def train(rows, strength_penalty=10, *, calibrate_penalty=False):
    if len(rows) < 3:
        raise ValueError("Need at least three training coupons with readable inputs")
    folds = np.array_split(np.random.default_rng(499).permutation(len(rows)), min(5, len(rows)))
    vectors = [None] * len(rows)
    for fold in folds:
        held = set(fold.tolist())
        local = bases([r for i, r in enumerate(rows) if i not in held], strength_penalty)
        for i in held:
            vectors[i] = combine(local, rows[i]["inputs"])[1]
    # Preserve the established training-only score used to select sensor penalties.
    targets = ("strength",) if calibrate_penalty else ("curve",)
    return dict(base=bases(rows, strength_penalty), fusion=heads(rows, vectors, strength_penalty, targets=targets))


def predict(model, inputs):
    detail, vector = combine(model["base"], inputs)
    strengths = [detail[m]["strength"] for m in MODES if "strength" in detail[m]]
    fused = {"strength": float(np.mean(strengths))} if strengths else {}
    if vector is not None and "curve" in model["fusion"]:
        fused["curve"] = apply(model["fusion"]["curve"], vector)
    detail["fusion"] = fused
    return detail

