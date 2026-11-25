#!/usr/bin/env python3
"""Apriori stage 1 mapper (M2): one "product_id<TAB>1" line per distinct item in each basket.

Input: transactions.txt lines (product_ids separated by spaces).
Python 3.5 compatible (the nodemanager runs Debian 9): no f-strings, no type-hint syntax.
Print nothing to stdout except key<TAB>value lines.
"""
import sys


def main():
    for line in sys.stdin:
        # TODO (M2): emit each distinct product_id in the basket with count 1.
        pass


if __name__ == "__main__":
    main()
