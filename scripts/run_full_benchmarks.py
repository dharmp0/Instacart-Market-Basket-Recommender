# AI-assisted: drafted with Claude, reviewed and modified by Dharm Patel.
"""Scaling benchmark on the full data and its HDFS scaled copies (Phase 11, extends section 10).

Section 10 times the M3 pipeline (clean orders -> baskets -> FP-Growth) on the 5% sample,
where fixed Spark overhead hides any parallel speedup. This script times the same pipeline
on 32M to 162M order lines: the full Kaggle data (x1) and the Phase 2 copies on HDFS
(x3, x5, built by scripts/make_scaled.py), then at several core counts on x1.

Run inside the jupyter container with the cluster up (not while a notebook kernel uses Spark,
because both would open the same embedded Hive metastore):
    docker exec jupyter python scripts/run_full_benchmarks.py --factors 1 3 5 --cores 2 4 8 --runs 2
Writes results/benchmarks/full/benchmarks.csv, which notebook section 10 reads if present.
"""

import argparse
import os
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--factors", type=int, nargs="*", default=[1, 3, 5], help="data multiples (size scaling)")
parser.add_argument("--cores", type=int, nargs="*", default=[2, 4, 8], help="local[N] settings on x1")
parser.add_argument("--runs", type=int, default=2, help="timed runs per setting")
args = parser.parse_args()

# config reads RUN_MODE when it is imported: the full data, not the sample.
os.environ["RUN_MODE"] = "full"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.benchmarks import timed_runs  # noqa: E402
from src.cleaning import build_baskets, clean_orders  # noqa: E402
from src.fpgrowth import run_fp_growth  # noqa: E402
from src.scaling import load_scaled  # noqa: E402
from src.spark_session import get_spark  # noqa: E402

SUPPORT = 0.01                                     # same as section 10's BENCH_SUPPORT
OUT = config.RESULTS_DIR / "benchmarks" / "full" / "benchmarks.csv"


def pipeline(session, factor):
    """Section 10's workload, reading the x`factor` copy from HDFS instead of copying in memory."""
    orders = load_scaled(session, factor, "orders", mode="full")
    lines = load_scaled(session, factor, "order_products__prior", mode="full")
    orders_clean, _ = clean_orders(orders)
    itemsets, _, _ = run_fp_growth(build_baskets(lines, orders_clean), min_support=SUPPORT)
    return itemsets                                # counted inside the timer by timed_runs


def main():
    if not config.HAS_HDFS:
        sys.exit("HDFS is not reachable: this benchmark reads the full data and scaled copies from HDFS.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.unlink(missing_ok=True)                    # timed_runs appends; start clean
    started = time.perf_counter()

    # Size scaling at all cores. No warm-up run: at these sizes one extra pass per setting would
    # cost minutes, and the first-run cost (JIT, cold HDFS reads) is small next to the work.
    session = get_spark(master="local[*]", driver_memory="6g")
    for factor in args.factors:
        result = timed_runs("size", "x{}".format(factor), lambda: pipeline(session, factor),
                            runs=args.runs, warmup=0, output=OUT)
        print("x{}: mean {:.1f}s over {} runs ({:.0f} min elapsed)".format(
            factor, result["mean"], args.runs, (time.perf_counter() - started) / 60), flush=True)

    # Core scaling on the full data (x1).
    for cores in args.cores:
        session = get_spark(master="local[{}]".format(cores), driver_memory="6g")
        result = timed_runs("cores", "local[{}]".format(cores), lambda: pipeline(session, 1),
                            runs=args.runs, warmup=0, output=OUT)
        print("local[{}]: mean {:.1f}s ({:.0f} min elapsed)".format(
            cores, result["mean"], (time.perf_counter() - started) / 60), flush=True)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
