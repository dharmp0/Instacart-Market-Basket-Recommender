#!/usr/bin/env python3
"""Apriori reducer (M2), shared by both stages: sum counts per key, keep keys >= min support.

Input arrives sorted by key. The minimum support count comes from the MIN_SUPPORT_COUNT
environment variable (pass it with -cmdenv MIN_SUPPORT_COUNT=<n>).
Python 3.5 compatible: no f-strings, no type-hint syntax.

The same script is the combiner: `reducer_sum.py --combiner` sums without filtering.
A combiner only sees one map task's output, so a product that is rare inside one split
can still be frequent overall; the min support filter must only run in the reducer.
AI-assisted: drafted with Claude, reviewed and modified by Aatmik Bhagat.
"""
import os
import sys


def main():
    combiner = "--combiner" in sys.argv[1:]
    # combiner mode keeps every key (min support 1); reducer mode applies the threshold
    min_support = 1 if combiner else int(os.environ.get("MIN_SUPPORT_COUNT", "1"))
    write = sys.stdout.write

    current_key = None
    current_count = 0
    for line in sys.stdin:
        line = line.rstrip("\r\n")
        if not line:
            continue
        # rpartition on the LAST tab: works for item keys ("24852") and pair keys ("13,47")
        key, _, value = line.rpartition("\t")
        try:
            count = int(value)
        except ValueError:
            continue                    # skip a malformed line instead of failing the task
        if key == current_key:
            current_count += count      # same key as the line before: keep adding
        else:
            # input is sorted, so a new key means the previous one is complete
            if current_key is not None and current_count >= min_support:
                write(current_key + "\t" + str(current_count) + "\n")
            current_key = key
            current_count = count
    if current_key is not None and current_count >= min_support:
        write(current_key + "\t" + str(current_count) + "\n")


if __name__ == "__main__":
    main()