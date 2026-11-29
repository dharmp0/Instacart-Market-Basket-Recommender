# AI-assisted: drafted with Claude, reviewed and modified by Dharm Patel.
"""Build the development sample: a fraction of USERS (not rows) with all of their data.

Sampling by user_id keeps every sampled user's full order history and every basket
whole, so per-user features, baskets and the train/test split all stay valid.
Row sampling would cut baskets in half and break Apriori, ALS and the evaluation.

Reads  data/<table>.csv          (the six Kaggle CSVs)
Writes data/sample/<table>.csv.gz and results/sample_profile.csv

Run inside the jupyter container (pandas is pinned there):
    docker exec jupyter python scripts/make_sample.py
or with any Python that has pandas and numpy:
    python scripts/make_sample.py --fraction 0.05 --seed 42
"""

import argparse
import gzip
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import config  # noqa: E402

# mtime=0 drops the timestamp from the gzip header, so re-running with the same seed
# produces byte-identical files and git does not see spurious changes.
GZIP = {"method": "gzip", "mtime": 0}
# pandas writes os.linesep by default (CRLF on Windows); the originals use LF.
LINE_END = "\n"

ORDERS_DTYPES = {
    "order_id": "int32", "user_id": "int32", "eval_set": "str", "order_number": "int16",
    "order_dow": "int8", "order_hour_of_day": "int8", "days_since_prior_order": "float64",
}
ORDER_PRODUCTS_DTYPES = {
    "order_id": "int32", "product_id": "int32", "add_to_cart_order": "int16", "reordered": "int8",
}
DIMENSIONS = ("products", "aisles", "departments")


def sample_users(orders, fraction, seed):
    """Pick `fraction` of distinct user_ids without replacement, reproducibly."""
    users = np.sort(orders["user_id"].unique())
    size = int(round(fraction * len(users)))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(users, size=size, replace=False)), len(users)


def filter_order_products(path, order_ids, chunksize):
    """Stream one order_products file and keep rows of the sampled orders.

    The prior file has 32M rows (about 580 MB), so it is read in chunks with compact
    dtypes; the full-data totals needed for the profile are accumulated on the way.
    """
    kept = []
    totals = {"rows": 0, "reordered": 0, "orders": set()}
    for chunk in pd.read_csv(path, dtype=ORDER_PRODUCTS_DTYPES, chunksize=chunksize):
        totals["rows"] += len(chunk)
        totals["reordered"] += int(chunk["reordered"].sum())
        totals["orders"].update(chunk["order_id"].unique().tolist())
        kept.append(chunk[chunk["order_id"].isin(order_ids)])
    return pd.concat(kept, ignore_index=True), totals


def basket_profile(n_rows, n_reordered, n_orders):
    return {"mean_basket_size": n_rows / n_orders, "reorder_rate": n_reordered / n_rows}


def check(label, passed, detail=""):
    print("  [{}] {}{}".format("PASS" if passed else "FAIL", label, " (" + detail + ")" if detail else ""))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fraction", type=float, default=config.SAMPLE_FRACTION)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--src", type=Path, default=config.DATA_DIR)
    parser.add_argument("--out", type=Path, default=config.SAMPLE_DIR)
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    args = parser.parse_args()

    missing = [t for t in config.TABLES if not (args.src / (t + ".csv")).is_file()]
    if missing:
        sys.exit("Missing {} in {}: download the Kaggle CSVs first.".format(", ".join(missing), args.src))
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # 1. Choose users, keep all of their orders (prior, train and test).
    orders = pd.read_csv(args.src / "orders.csv", dtype=ORDERS_DTYPES)
    users, n_users_full = sample_users(orders, args.fraction, args.seed)
    orders_s = orders[orders["user_id"].isin(users)]
    order_ids = orders_s["order_id"].to_numpy()
    print("Sampled {:,} of {:,} users ({:.2%}), seed {}".format(
        len(users), n_users_full, len(users) / n_users_full, args.seed))

    # 2. Keep every basket line of those orders.
    prior_s, prior_full = filter_order_products(args.src / "order_products__prior.csv", order_ids, args.chunksize)
    train_s, train_full = filter_order_products(args.src / "order_products__train.csv", order_ids, args.chunksize)

    # 3. Write the sample (same columns and null formatting as the originals).
    outputs = {"orders": orders_s, "order_products__prior": prior_s, "order_products__train": train_s}
    for name, frame in outputs.items():
        frame.to_csv(args.out / (name + ".csv.gz"), index=False, compression=GZIP, lineterminator=LINE_END)
    # Dimension tables are small and shared by everyone: copy them byte for byte.
    products = pd.read_csv(args.src / "products.csv")
    for name in DIMENSIONS:
        raw = (args.src / (name + ".csv")).read_bytes()
        (args.out / (name + ".csv.gz")).write_bytes(gzip.compress(raw, mtime=0))

    # 4. Integrity checks: whole baskets and a valid train/test split per user.
    print("\nIntegrity checks")
    ok = True
    last = orders_s[orders_s["eval_set"] != "prior"].groupby("user_id").size()
    ok &= check("every sampled user has exactly one train/test order",
                len(last) == len(users) and bool((last == 1).all()))
    sampled_prior_orders = set(orders_s.loc[orders_s["eval_set"] == "prior", "order_id"])
    ok &= check("prior lines belong only to sampled prior orders",
                set(prior_s["order_id"].unique()) <= sampled_prior_orders)
    ok &= check("train lines belong only to sampled train orders",
                set(train_s["order_id"].unique()) <= set(orders_s.loc[orders_s["eval_set"] == "train", "order_id"]))
    ok &= check("baskets are whole (every sampled prior order has its lines)",
                set(prior_s["order_id"].unique()) == (sampled_prior_orders & prior_full["orders"]))
    ok &= check("all product_ids exist in products.csv",
                bool(pd.concat([prior_s["product_id"], train_s["product_id"]]).isin(products["product_id"]).all()))

    # 5. Representativeness: the sample should look like the full data on key measures.
    def profile(o, n_users, prior_rows, prior_reordered, prior_orders):
        stats = {
            "users": n_users,
            "orders": len(o),
            "orders_per_user": len(o) / n_users,
            "mean_days_since_prior": o["days_since_prior_order"].mean(),
            "test_user_share": (o["eval_set"] == "test").sum() / n_users,
            "prior_lines": prior_rows,
        }
        stats.update(basket_profile(prior_rows, prior_reordered, prior_orders))
        return stats

    full = profile(orders, n_users_full, prior_full["rows"], prior_full["reordered"], len(prior_full["orders"]))
    sample = profile(orders_s, len(users), len(prior_s), int(prior_s["reordered"].sum()),
                     prior_s["order_id"].nunique())
    table = pd.DataFrame({"full": full, "sample": sample})
    table["sample_vs_full"] = table["sample"] / table["full"]
    print("\nSample vs full")
    print(table.to_string(float_format=lambda v: "{:,.4f}".format(v)))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(config.RESULTS_DIR / "sample_profile.csv", index_label="measure", lineterminator=LINE_END)

    print("\nFiles written to {}".format(args.out))
    total = 0
    for name in config.TABLES:
        path = args.out / (name + ".csv.gz")
        rows = len(outputs[name]) if name in outputs else None
        total += path.stat().st_size
        print("  {:<28} {:>10} rows  {:>7.2f} MB".format(
            path.name, "{:,}".format(rows) if rows is not None else "(copy)", path.stat().st_size / 1e6))
    print("  total {:.1f} MB, {:.0f} s".format(total / 1e6, time.perf_counter() - started))

    if not ok:
        sys.exit("Integrity checks failed")


if __name__ == "__main__":
    main()
