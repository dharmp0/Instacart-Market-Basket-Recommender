# AI-assisted: drafted with Claude, reviewed and modified by Dharm Patel.
"""Build the 3x and 5x scaled copies and verify them (section 2, used by section 10).

Run inside the jupyter container (needs Spark):
    docker exec jupyter python scripts/make_scaled.py --mode full --factors 3 5
With the cluster up, the copies go to hdfs:///instacart/scaled/<mode>_x<k>/<table>/;
without it, to data/scaled/ (gitignored). Writes results/scaled_counts.csv.
"""

import argparse
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--mode", choices=("sample", "full"), default="full",
                    help="which data set to enlarge (default: full)")
parser.add_argument("--factors", type=int, nargs="+", default=[3, 5])
args = parser.parse_args()

# config reads RUN_MODE when it is imported, so set it first.
os.environ["RUN_MODE"] = args.mode
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import config, scaling  # noqa: E402
from src.spark_session import get_spark  # noqa: E402


def main():
    spark = get_spark("CP422 scaled copies")
    print("Mode {} on {} (raw data {})".format(args.mode, config.ENVIRONMENT, config.PATHS.raw))

    base = scaling.profile(spark, 1)
    base["seconds_to_write"] = 0.0
    base["size_bytes"] = sum(scaling.path_size_bytes(spark, config.raw_table_path(t))
                             for t in scaling.SCALED_TABLES)
    rows = [base]

    ok = True
    for factor in args.factors:
        seconds = scaling.make_scaled_copies(spark, factor)
        stats = scaling.profile(spark, factor)
        stats["seconds_to_write"] = sum(seconds.values())
        stats["size_bytes"] = sum(scaling.path_size_bytes(spark, config.scaled_table_path(factor, t))
                                  for t in scaling.SCALED_TABLES)
        rows.append(stats)
        # Every count must be exactly factor x base: anything else means a lost or
        # colliding copy. Basket size must not change at all.
        checks = {
            "orders rows": stats["orders_rows"] == factor * base["orders_rows"],
            "distinct order_id": stats["distinct_order_id"] == factor * base["distinct_order_id"],
            "distinct user_id": stats["distinct_user_id"] == factor * base["distinct_user_id"],
            "prior rows": stats["prior_rows"] == factor * base["prior_rows"],
            "prior distinct order_id": stats["prior_distinct_order_id"] == factor * base["prior_distinct_order_id"],
            "mean basket size": abs(stats["mean_basket_size"] - base["mean_basket_size"]) < 1e-9,
        }
        print("x{}: {:,} prior rows, {:.2f} GB, written in {:.0f}s".format(
            factor, stats["prior_rows"], stats["size_bytes"] / 1e9, stats["seconds_to_write"]))
        for label, passed in checks.items():
            rule = "unchanged" if label == "mean basket size" else "= {} x base".format(factor)
            print("  [{}] {} {}".format("PASS" if passed else "FAIL", label, rule))
            ok &= passed

    table = pd.DataFrame(rows)
    table.insert(0, "mode", args.mode)
    out = config.RESULTS_DIR / "scaled_counts_{}.csv".format(args.mode)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, lineterminator="\n")
    print(table.to_string(index=False))
    print("Saved", out)
    spark.stop()
    if not ok:
        sys.exit("Scaled copy checks failed")


if __name__ == "__main__":
    main()
