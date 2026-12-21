"""Measure the actual Flask optimisation route with repeatable synthetic prices."""

import argparse
from contextlib import redirect_stdout
import json
import statistics
from importlib.metadata import version
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

# Resolve the repo's frontend, even when run as python scripts/benchmark_optimizer.py.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=int, default=4, choices=range(2, 26), metavar="2–25")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=1)
    parser.add_argument("--algorithm", choices=("vqe", "qaoa"), default="vqe")
    args = parser.parse_args()
    if args.runs < 1 or args.maxiter < 1:
        parser.error("--runs and --maxiter must be positive")

    rng = np.random.default_rng(42)
    tickers = [f"TEST{i:02}" for i in range(args.assets)]
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (252, args.assets)), axis=0)),
        columns=tickers,
        index=pd.date_range("2023-01-01", periods=252, freq="B"),
    )
    payload = {
        "tickers": ",".join(tickers),
        "backend": "local_simulator",
        "algorithm": args.algorithm,
        "maxiter": args.maxiter,
        "reps": 1,
        "qaoa_layers": 1,
        "warm_start": False,
        "num_assets_select": min(3, args.assets),
        "profile": True,
    }
    if args.assets >= 20:
        print("Large statevector run; allow for substantial memory and runtime.", file=sys.stderr)

    # OpenBB may print first-run setup messages during the app import.
    with redirect_stdout(sys.stderr):
        from frontend import app as frontend

    samples = []
    with patch.object(frontend, "fetch_stock_data", return_value=prices):
        with frontend.app.test_client() as client:
            for _ in range(args.runs):
                response = client.post("/optimize", json=payload)
                data = response.get_json()
                if response.status_code != 200 or not data or not data.get("success"):
                    raise SystemExit(f"Optimiser error (HTTP {response.status_code}): {data}")
                samples.append(data["timings_ms"])
    print(json.dumps({
        "qiskit": version("qiskit"),
        "assets": args.assets,
        "price_rows": len(prices),
        "data_seed": 42,
        "algorithm": args.algorithm,
        "maxiter": args.maxiter,
        "samples_ms": samples,
        "median_ms": {
            key: statistics.median(sample[key] for sample in samples)
            for key in samples[0]
        },
    }, indent=2))


if __name__ == "__main__":
    main()
