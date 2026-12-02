"""Coupon-level features shared by training and interactive prediction."""
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from PIL import Image

MODES = ("depth", "image", "ddc0")


def summary(values):
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValueError("No finite measurements")
    return [float(np.mean(values)), float(np.std(values)), *np.percentile(values, [5, 25, 50, 75, 95]).tolist()]


def extract(mode, path):
    if mode == "depth":
        grid = pd.read_csv(path, skiprows=22, header=None).to_numpy(dtype=float)
        if min(grid.shape) < 4:
            raise ValueError("Expected a two-dimensional Keyence height map")
        result = [float(np.isfinite(grid).mean())]
        for band in np.array_split(grid, 4, axis=1):
            result.extend(summary(band))
        return result
    if mode == "image":
        with Image.open(path) as im:
            if im.format != "PNG":
                raise ValueError("Expected a PNG image")
            pixels = np.asarray(im.convert("RGB").resize((96, 96)), dtype=float) / 255
        gray = pixels.mean(axis=2)
        result = []
        for channel in pixels.transpose(2, 0, 1):
            result.extend(summary(channel))
        for band in np.array_split(gray, 4, axis=1):
            result.extend(summary(np.abs(np.diff(band, axis=1))))
        return result
    columns = [f"chan{i}" for i in [*range(16, 32), *range(48, 64)]]
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        raw = db.execute("SELECT " + ",".join(columns) + " FROM Messwerte ORDER BY id").fetchall()
    finally:
        db.close()
    signal = np.asarray(raw, dtype=float)
    if not signal.size or not np.isfinite(signal).all():
        raise ValueError("Empty or nonfinite spectrum")
    envelope = np.abs(signal - np.median(signal, axis=0)).mean(axis=1)
    active = signal[envelope >= np.percentile(envelope, 50)]
    return np.concatenate([active.mean(axis=0), active.std(axis=0), np.percentile(active, 95, axis=0)]).tolist()

