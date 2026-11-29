#!/usr/bin/env python3
"""Apriori stage 1 mapper (M2): one "product_id<TAB>1" line per distinct item in each basket.

Input: transactions.txt lines (product_ids separated by spaces).
Python 3.5 compatible (the nodemanager runs Debian 9): no f-strings, no type-hint syntax.
Print nothing to stdout except key<TAB>value lines.

The support count of a product is the number of baskets that contain it, so each basket
emits each of its products once and the reducer adds up the 1s per product_id.
AI-assisted: drafted with Claude, reviewed and modified by Aatmik Bhagat.
"""
import sys


def main():
    write = sys.stdout.write
    for line in sys.stdin:
        items = line.split()          # split() on whitespace also drops the trailing newline
        # set(): count a product at most once per basket, even if a line repeats it
        for item in set(items):
            write(item + "\t1\n")


if __name__ == "__main__":
    main()