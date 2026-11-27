"""Local fallback for the Hadoop Streaming Apriori pipeline, plus helpers to load its output.

run_apriori_local runs the SAME mapreduce/*.py scripts as YARN, joined by Unix-style pipes:
    mapper | sort | combiner | reducer
`sort` stands in for Hadoop's shuffle-and-sort: it brings equal keys together, which is all
the reducer needs. So the notebook proves the MapReduce logic even without the cluster.

Command line (no Spark needed), to build transactions.txt before M3's export exists:
    python3 -m src.apriori_local build data/sample/order_products__prior.csv.gz data/curated/sample/transactions_local.txt
"""

import csv
import gzip
import math
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

# pandas is imported inside the loaders, so `python3 -m src.apriori_local build` works on a
# plain Python install with no extra packages.

MAPREDUCE_DIR = Path(__file__).resolve().parents[1] / "mapreduce"


def _open_text(path):
    """Open .csv or .csv.gz as text."""
    path = str(path)
    return gzip.open(path, "rt", newline="") if path.endswith(".gz") else open(path, newline="")


def build_transactions(order_products_path, out_path):
    """order_products__prior(.csv/.csv.gz) -> transactions.txt (one basket per line, ids space-separated).

    Same format as M3's contract. Every row of order_products__prior already belongs to a prior
    order, so no join with orders is needed. Returns the number of baskets written.
    """
    baskets = OrderedDict()                     # order_id -> set of product_ids (no duplicates)
    with _open_text(order_products_path) as f:
        for row in csv.DictReader(f):
            baskets.setdefault(row["order_id"], set()).add(row["product_id"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as out:
        for items in baskets.values():
            out.write(" ".join(sorted(items, key=int)) + "\n")
    return len(baskets)


def _input_files(input_path):
    """transactions.txt may be one file or a Spark output folder of part files."""
    p = Path(str(input_path).replace("file://", ""))
    if p.is_dir():
        return sorted(str(f) for f in p.glob("part-*"))
    return [str(p)]


def _pipe(input_files, mapper, output_file, min_count, env=None):
    """cat input | python3 mapper | sort | reducer --combiner | reducer  (one MapReduce stage)."""
    env = dict(os.environ, **(env or {}), LC_ALL="C", MIN_SUPPORT_COUNT=str(min_count))
    py = sys.executable or "python3"
    mapper_cmd = [py, str(MAPREDUCE_DIR / mapper)]
    reducer = str(MAPREDUCE_DIR / "reducer_sum.py")
    with open(output_file, "w") as out:
        m = subprocess.Popen(mapper_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        s = subprocess.Popen(["sort"], stdin=m.stdout, stdout=subprocess.PIPE, env=env)
        c = subprocess.Popen([py, reducer, "--combiner"], stdin=s.stdout, stdout=subprocess.PIPE, env=env)
        r = subprocess.Popen([py, reducer], stdin=c.stdout, stdout=out, env=env)
        m.stdout.close(); s.stdout.close(); c.stdout.close()   # let SIGPIPE propagate
        for name in input_files:                               # the "cat" step
            with open(name, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    m.stdin.write(chunk)
        m.stdin.close()
        codes = [p.wait() for p in (m, s, c, r)]
    if any(codes):
        raise RuntimeError("local MapReduce pipe failed for {} (exit codes {})".format(mapper, codes))


def run_apriori_local(input_path, support=0.01, output_dir=None):
    """Run both Apriori stages locally; returns a dict with counts, timings and the output folder.

    support: fraction of baskets (0.01 = 1%), converted to an absolute count ceil(support * N)
    because the reducer compares raw basket counts. Output files match the YARN run's layout:
    frequent_items.txt, frequent_pairs.txt and n_baskets.txt in output_dir.
    """
    files = _input_files(input_path)
    n = 0
    for name in files:
        with open(name) as f:
            n += sum(1 for line in f if line.strip())
    min_count = int(math.ceil(support * n))
    out = Path(output_dir or Path(files[0]).parent / "apriori_local")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    _pipe(files, "mapper_items.py", out / "frequent_items.txt", min_count)
    t1 = time.perf_counter()
    _pipe(files, "mapper_pairs.py", out / "frequent_pairs.txt", min_count,
          env={"FREQ_ITEMS_FILE": str(out / "frequent_items.txt")})
    t2 = time.perf_counter()
    (out / "n_baskets.txt").write_text(str(n))

    def lines(p):
        with open(p) as f:
            return sum(1 for _ in f)
    return {"output_dir": str(out), "n_baskets": n, "min_support": support, "min_count": min_count,
            "n_freq_items": lines(out / "frequent_items.txt"),
            "n_freq_pairs": lines(out / "frequent_pairs.txt"),
            "stage1_sec": round(t1 - t0, 2), "stage2_sec": round(t2 - t1, 2)}


def load_apriori_output(folder):
    """Read one run (YARN or local) -> (items DataFrame, pairs DataFrame, number of baskets)."""
    import pandas as pd
    folder = Path(folder)
    items = pd.read_csv(folder / "frequent_items.txt", sep="\t", header=None,
                        names=["product_id", "count"])
    pairs = pd.read_csv(folder / "frequent_pairs.txt", sep="\t", header=None,
                        names=["pair", "count"], dtype={"pair": str})
    ab = pairs["pair"].str.split(",", expand=True).astype(int)
    pairs = pd.DataFrame({"a": ab[0], "b": ab[1], "count": pairs["count"]})
    n = int((folder / "n_baskets.txt").read_text().strip())
    return items, pairs, n


def pairs_to_rules(items, pairs, n_transactions):
    """Both rule directions per frequent pair, with support, confidence and lift.

    confidence(A->B) = count(A,B) / count(A);  lift(A->B) = confidence / (count(B) / N).
    Both item counts always exist: Apriori guarantees each item of a frequent pair is frequent.
    """
    import pandas as pd
    cnt = items.set_index("product_id")["count"]
    fwd = pairs.rename(columns={"a": "antecedent", "b": "consequent"})
    rev = pairs.rename(columns={"b": "antecedent", "a": "consequent"})
    rules = pd.concat([fwd, rev], ignore_index=True).rename(columns={"count": "pair_count"})
    rules["antecedent_count"] = rules["antecedent"].map(cnt)
    rules["consequent_count"] = rules["consequent"].map(cnt)
    rules["support"] = rules["pair_count"] / n_transactions
    rules["confidence"] = rules["pair_count"] / rules["antecedent_count"]
    rules["lift"] = rules["confidence"] / (rules["consequent_count"] / n_transactions)
    return rules


def read_transactions(input_path):
    """transactions.txt -> list of sets of ints (small sample only; used by the bootstrap)."""
    baskets = []
    for name in _input_files(input_path):
        with open(name) as f:
            for line in f:
                if line.strip():
                    baskets.append(set(int(x) for x in line.split()))
    return baskets


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "build":
        print("wrote {:,} baskets to {}".format(build_transactions(sys.argv[2], sys.argv[3]), sys.argv[3]))
    else:
        print("usage: python3 -m src.apriori_local build <order_products__prior.csv[.gz]> <transactions.txt>")