"""Helpers for the Topic 1 starter notebook: build the sample index, read the four data types, plot one coupon."""
import csv
import itertools
import re
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

DATA_ROOT = Path(__file__).parent / "data" / "Topic 1 Dataset"
VIS_COLS = [f"chan{i}" for i in range(16, 32)]   # channels 1-16
NIR_COLS = [f"chan{i}" for i in range(48, 64)]   # channels 17-32
PIXEL_UM = 23.39                                  # depth-map pixel size (um), from the file header

GROUP_CONDITIONS = {
    "0328_GapVariation": "gap 0.0-0.9 mm",
    "0416_GapVariation": "gap 0.0-0.8 mm",
    "0509_GapPowerVariation": "gap 0.2 / 0.4 mm x power 4.4-5.0 kW",
    "0521_CoverGlass": "cover glass (bad / good), Y offset 0 / 80 mm",
    "0531_Baseline": "none (baseline repeats)",
    "0604_PowerVariation": "power 2.3-6.0 kW",
    "0611_LaserBeamDefocusVariation": "defocus -6 to +6 mm",
    "0614_PowerGapDefocus": "power, gap, defocus (not in names)",
    "0618_PowerGapDefocus": "power, gap, defocus (not in names)",
    "0620_PowerGapDefocus": "power, gap, defocus (not in names)",
    "0716_PowerGapDefocus": "power, gap, defocus (not in names)",
    "0719_Baseline": "none (baseline repeats)",
    "0723_GapVariation": "gap 0.0-0.6 mm",
    "0725_DefocusVariation": "defocus -4 to +4 mm",
}


# ---------------------------------------------------------------- loaders
def load_curve(path):
    '''Tensile curve CSV -> displacement (mm), force (N). The file stores force in kN.'''
    df = pd.read_csv(path, skiprows=[1], encoding="utf-8-sig")   # row 1 holds the units
    return df["Displacement"].to_numpy(float), df["Force"].to_numpy(float) * 1000


def load_depth(path):
    '''Keyence height map (mm), normally 769 x 1025 (a few are slightly larger); invalid pixels are NaN.'''
    with open(path, encoding="utf-8-sig") as f:
        meta = {r[0]: r[1:] for r in itertools.islice(csv.reader(f), 22) if r}
    shape = (int(meta["Vertical"][0]), int(meta["Horizontal"][0]))
    z = pd.read_csv(path, skiprows=22, header=None, encoding="utf-8-sig").to_numpy(float)
    assert z.shape == shape, (z.shape, shape)
    return z


def load_image(path):
    '''Keyence surface image as an RGB uint8 array, about 769 x 1025 x 3 (768 x 1024 in some groups).'''
    return np.asarray(Image.open(path).convert("RGB"))


def load_ddc0(path):
    '''32-channel spectrum from a ddc0.db file -> t (N,) in s, X (N, 32).

    Columns 0-15 = VIS channels 1-16 (chan16-31), columns 16-31 = NIR channels 17-32 (chan48-63).
    This mapping comes from the channel masks in the .ini/.info files; it is not labelled in the data.
    '''
    uri = Path(path).resolve().as_uri() + "?mode=ro"     # as_uri() escapes '#' in folder names
    con = sqlite3.connect(uri, uri=True)
    try:
        cols = ", ".join(["time"] + VIS_COLS + NIR_COLS)
        rows = con.execute(f"SELECT {cols} FROM Messwerte ORDER BY id").fetchall()
    finally:
        con.close()
    # time strings look like 2024-05-31_09h45m24.096737
    hms = [re.search(r"(\d+)h(\d+)m([\d.]+)$", r[0]).groups() for r in rows]
    t = np.array([int(h) * 3600 + int(m) * 60 + float(s) for h, m, s in hms])
    X = np.array([r[1:] for r in rows], dtype=float)
    return t - t[0], X


# ---------------------------------------------------------------- sample index
def strip_ext(name):
    return re.sub(r"\.(csv|png)$", "", name, flags=re.I)


def norm_key(name):
    '''Matching key: no extension, spaces, underscores, case, or trailing Top/Bottom.'''
    s = strip_ext(name).replace(" ", "").lower()
    s = re.sub(r"(top|bottom)$", "", s)
    return s.replace("_", "")


def folder_time(folder):
    '''Seconds of day from a spectrum sub-folder name like 2024-05-31_09h45m24.003_#4310.'''
    m = re.search(r"(\d+)h(\d+)m([\d.]+?)_", folder.name)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


def curve_peak_N(path):
    return load_curve(path)[1].max()


def build_index(data_root=DATA_ROOT, base=None):
    '''One row per coupon: group, strength label, which data exist, file paths, train/test split.

    - Coupons = sub-folders of Laser_Welding_Spectrum.
    - Label = strength.csv if the group has one, else peak of the tensile curve (label_source says which).
    - File names are matched after norm_key() (fixes case, spaces, underscores, Top/Bottom suffixes).
    - If both spectrum sub-folders have ddc0.db, the earlier recording is used.
    - Split: 20% of the labelled coupons of each group (random_state=0) are "test"; groups with < 5 labelled
      coupons are all "train"; unlabelled coupons have an empty split.
    Returns (index, unmatched), where unmatched lists files that matched no coupon.
    Paths are relative to `base` (default: the folder of this file).
    '''
    data_root = Path(data_root)
    base = Path(base) if base else Path(__file__).parent
    rel = lambda p: p.relative_to(base).as_posix() if p is not None else ""
    rows, unmatched = [], []

    for gdir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        g = gdir.name
        samples = sorted(d.name for d in (gdir / "Laser_Welding_Spectrum").iterdir() if d.is_dir())
        key2sid = {norm_key(s): s for s in samples}
        assert len(key2sid) == len(samples), f"matching keys collide in {g}"

        def match(names, kind, allowed_ext=None):
            out = {}
            for name in names:
                if allowed_ext and not name.lower().endswith(allowed_ext):
                    unmatched.append((g, kind, name, f"not a {allowed_ext} file"))
                    continue
                sid = key2sid.get(norm_key(name))
                if sid is None:
                    unmatched.append((g, kind, name, "no coupon with this name"))
                elif sid in out:
                    unmatched.append((g, kind, name, f"second file for {sid}"))
                else:
                    out[sid] = name
            return out

        def list_dir(sub):
            d = gdir / sub
            return sorted(f.name for f in d.iterdir() if f.is_file()) if d.is_dir() else []

        curves = match(list_dir("Tensile_Strength/curve"), "curve", ".csv")
        depths = match(list_dir("Keyence_Surface_Depth_Image"), "depth", ".csv")
        images = match(list_dir("Keyence_Surface_Image"), "image", ".png")

        table = {}
        sfile = gdir / "Tensile_Strength" / "strength.csv"
        if sfile.exists():
            st = pd.read_csv(sfile, encoding="utf-8-sig")
            ids = st["sample_id"].astype(str).str.strip()
            val = dict(zip(ids, st["strength"]))
            table = {sid: float(val[name]) for sid, name in match(ids, "strength.csv").items()}

        for sid in samples:
            sub = sorted((d for d in (gdir / "Laser_Welding_Spectrum" / sid).iterdir() if d.is_dir()),
                         key=folder_time)
            ddc0 = [f for d in sub for f in d.glob("*_ddc0.db")]   # in time order
            curve = gdir / "Tensile_Strength" / "curve" / curves[sid] if sid in curves else None
            if sid in table:
                strength, source = table[sid], "strength_csv"
            elif curve is not None:
                strength, source = curve_peak_N(curve), "curve_peak"
            else:
                strength, source = np.nan, "none"
            rows.append(dict(
                sample_id=sid, group=g, strength_N=strength, label_source=source,
                has_curve=curve is not None, has_depth=sid in depths, has_image=sid in images,
                ddc0_path=rel(ddc0[0]) if ddc0 else "",
                curve_path=rel(curve),
                depth_path=rel(gdir / "Keyence_Surface_Depth_Image" / depths[sid]) if sid in depths else "",
                image_path=rel(gdir / "Keyence_Surface_Image" / images[sid]) if sid in images else "",
            ))

    index = pd.DataFrame(rows)
    index["has_ddc0"] = index["ddc0_path"] != ""

    labelled = index[index["strength_N"].notna()]
    test_ids = []
    for _, d in labelled.groupby("group"):
        if len(d) >= 5:
            test_ids += list(train_test_split(d["sample_id"], test_size=0.2, random_state=0)[1])
    index["split"] = ""
    index.loc[labelled.index, "split"] = "train"
    index.loc[index["sample_id"].isin(test_ids), "split"] = "test"
    return index, pd.DataFrame(unmatched, columns=["group", "type", "file", "reason"])


# ---------------------------------------------------------------- plot
def plot_sample(img, z, t, X, disp, force, title=""):
    '''2 x 2 figure of one coupon: surface image, depth map, spectrum (VIS / NIR), tensile curve.'''
    vis_c, nir_c = "#0072B2", "#D55E00"
    fig = plt.figure(figsize=(13, 9), constrained_layout=True)
    outer = fig.add_gridspec(2, 2)
    ax_img = fig.add_subplot(outer[0, 0])
    ax_dep = fig.add_subplot(outer[0, 1])
    spec_gs = outer[1, 0].subgridspec(2, 1, hspace=0.05)
    ax_vis = fig.add_subplot(spec_gs[0])
    ax_nir = fig.add_subplot(spec_gs[1], sharex=ax_vis)
    ax_cur = fig.add_subplot(outer[1, 1])

    ax_img.imshow(img)
    ax_img.set_title("(a) Surface image")
    ax_img.axis("off")

    h, w = z.shape
    extent = [0, w * PIXEL_UM / 1000, h * PIXEL_UM / 1000, 0]
    im = ax_dep.imshow(z, cmap="viridis", extent=extent)
    ax_dep.set_title("(b) Surface depth map")
    ax_dep.set_xlabel("x (mm)"); ax_dep.set_ylabel("y (mm)")
    fig.colorbar(im, ax=ax_dep, label="height (mm)", shrink=0.8)

    ax_vis.plot(t * 1000, X[:, :16], color=vis_c, lw=0.8, alpha=0.7)
    ax_nir.plot(t * 1000, X[:, 16:], color=nir_c, lw=0.8, alpha=0.7)
    ax_vis.set_title("(c) Spectrum, 32 channels")
    ax_vis.set_ylabel("VIS ch 1-16\n(raw counts)")
    ax_nir.set_ylabel("NIR ch 17-32\n(raw counts)")
    ax_nir.set_xlabel("time (ms)")
    ax_vis.tick_params(labelbottom=False)

    i = np.argmax(force)
    ax_cur.plot(disp, force, color="0.2", lw=1.5)
    ax_cur.plot(disp[i], force[i], "o", color=nir_c, ms=8)
    ax_cur.annotate(f"peak = {force[i]:.0f} N", (disp[i], force[i]), xytext=(10, -15),
                    textcoords="offset points")
    ax_cur.set_title("(d) Tensile curve")
    ax_cur.set_xlabel("displacement (mm)"); ax_cur.set_ylabel("force (N)")

    for ax in (ax_vis, ax_nir, ax_cur):
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    return fig
