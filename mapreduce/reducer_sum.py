#!/usr/bin/env python3
"""Apriori reducer (M2), shared by both stages: sum counts per key, keep keys >= min support.

Input arrives sorted by key. The minimum support count comes from the MIN_SUPPORT_COUNT
environment variable (pass it with -cmdenv MIN_SUPPORT_COUNT=<n>).
Python 3.5 compatible: no f-strings, no type-hint syntax.
"""
import os
import sys


def main():
    min_support = int(os.environ.get("MIN_SUPPORT_COUNT", "1"))
    for line in sys.stdin:
        # TODO (M2): running total per key; print "key<TAB>count" when count >= min_support.
        pass


if __name__ == "__main__":
    main()
