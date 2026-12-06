"""Reproduce every number, table and figure in the manuscript.

    python run_all.py            # uses the data snapshot in data/ (exact replication)
    python run_all.py --refresh  # re-downloads Shiller + FRED first (results will
                                 # differ slightly as sources revise their data)
    python run_all.py --reuse    # skip the walk-forward if results/forecasts.csv exists
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import FEATURES, build_dataset
from src.models import walk_forward
from src.report import build_all

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    np.random.seed(42)

    t = time.time()
    data = build_dataset(refresh=args.refresh)
    print(f"Dataset: {len(data)} months, {data.index[0]:%Y-%m} to {data.index[-1]:%Y-%m} (origins)")

    fc_path = ROOT / "results" / "forecasts.csv"
    if args.reuse and fc_path.exists():
        fc = pd.read_csv(fc_path, index_col=0, parse_dates=True)
    else:
        fc, hp = walk_forward(data, FEATURES, oos_start="1965-01")
        fc.to_csv(fc_path)
        hp.to_csv(ROOT / "results" / "tables" / "hyperparameters.csv", index=False)

    tables = build_all(data, fc)
    pd.set_option("display.width", 200)
    print(tables["table2_main"].round(3).to_string())
    print(f"Done in {time.time() - t:.0f}s. Tables in results/tables, figures in results/figures.")
