"""Inspect one coupon's DDC0 recordings and look up its measured strength."""

import argparse
import csv
import re
import sqlite3
from contextlib import closing
from pathlib import Path


PROJECT = Path(__file__).resolve().parent


def inspect_recording(path):
    # Read-only mode also prevents SQLite from creating a missing file.
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        print(f"\nRecording: {path.name}")
        count = db.execute("SELECT COUNT(*) FROM Messwerte").fetchone()[0]
        print(f"Time samples: {count}")
        columns = db.execute("PRAGMA table_info(Messwerte)").fetchall()
        channels = [col[1] for col in columns if re.fullmatch(r"chan\d+", col[1])]
        # Example summaries for the entire recording, including any idle time.
        print("Channel     Minimum    Maximum       Mean")
        for name in channels:
            low, high, mean = db.execute(
                f'SELECT MIN("{name}"), MAX("{name}"), AVG("{name}") FROM Messwerte'
            ).fetchone()
            if mean is not None and (low != 0 or high != 0):
                print(f"{name:<10} {low:9g}  {high:9g}  {mean:9.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", default="0531_Baseline")
    parser.add_argument("sample_id", nargs="?", default="240531_Baseline_1")
    args = parser.parse_args()
    study = PROJECT / args.study
    folder = study / "Laser_Welding_Spectrum" / args.sample_id
    if not folder.is_dir():
        parser.exit(1, f"No spectrum folder at {folder}\n")

    files = sorted(folder.rglob("*_ddc0.db"))
    print(f"Coupon: {args.sample_id}\nDDC0 files: {len(files)}")
    for path in files:
        inspect_recording(path)

    # Look up the outcome separately. It is never a sensor feature.
    table = study / "Tensile_Strength" / "strength.csv"
    strength = None
    if table.is_file():
        with table.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["sample_id"].strip().casefold() == args.sample_id.casefold():
                    strength = row["strength"]
                    break
    print(f"\nMeasured strength: {strength or 'no table value available'}")


if __name__ == "__main__":
    main()
