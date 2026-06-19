"""
Feature generation step of the pipeline.

Reads the raw channel CSVs in --data-dir, normalizes them to the common schema
(via ingest.py), runs the campaign-consistency validation, and writes a single
tidy features file the prediction step consumes. Kept as plain CSV so the only
runtime dependencies are pandas + numpy (no parquet engine needed).

Run:  python src/generate_features.py --data-dir ./data --out ./features.csv
"""
import argparse
import json
import sys

import ingest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out", default="./features.csv")
    args = ap.parse_args()

    df = ingest.load_normalized(args.data_dir)
    report = ingest.validate(df)
    print("[features] validation:", json.dumps(report))
    df.to_csv(args.out, index=False)
    print(f"[features] wrote {args.out}  ({len(df)} normalized rows)")


if __name__ == "__main__":
    sys.path.insert(0, "src")
    main()
