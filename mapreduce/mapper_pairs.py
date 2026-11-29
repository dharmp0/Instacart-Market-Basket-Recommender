#!/usr/bin/env python3
"""Apriori stage 2 mapper (M2): emit "a,b<TAB>1" for each pair of frequent items in a basket.

The frequent items from stage 1 are shipped to every task with -files and read from the
task's working directory (frequent_items.txt), so pruning happens on the map side.
Python 3.5 compatible: no f-strings, no type-hint syntax.

Apriori principle: a pair can only be frequent if both of its items are frequent, so
infrequent items are dropped BEFORE pairs are generated. A basket with n items gives
n*(n-1)/2 pairs, so shrinking n first is what keeps stage 2 affordable.
AI-assisted: drafted with Claude, reviewed and modified by Aatmik Bhagat.
"""
import os
import sys

# Hadoop puts the -files copy in the working directory; the env var lets the local
# fallback (src/apriori_local.py) point at a file elsewhere.
FREQ_FILE = os.environ.get("FREQ_ITEMS_FILE", "frequent_items.txt")


def load_frequent_items(path):
    """Stage 1 output ("product_id<TAB>count") -> set of product_id strings for O(1) lookups."""
    frequent = set()
    with open(path) as f:
        for line in f:
            item = line.split("\t", 1)[0].strip()
            if item:
                frequent.add(item)
    return frequent


def main():
    frequent = load_frequent_items(FREQ_FILE)
    write = sys.stdout.write
    for line in sys.stdin:
        # keep frequent items only (Apriori pruning), de-duplicated
        kept = {item for item in line.split() if item in frequent}
        if len(kept) < 2:
            continue
        # numeric sort so (A, B) and (B, A) always become the same key "smaller,larger"
        items = sorted(kept, key=int)
        n = len(items)
        for x in range(n - 1):
            a = items[x]
            for y in range(x + 1, n):
                write(a + "," + items[y] + "\t1\n")


if __name__ == "__main__":
    main()