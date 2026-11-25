#!/usr/bin/env python3
"""Apriori stage 2 mapper (M2): emit "a,b<TAB>1" for each pair of frequent items in a basket.

The frequent items from stage 1 are shipped to every task with -files and read from the
task's working directory (frequent_items.txt), so pruning happens on the map side.
Python 3.5 compatible: no f-strings, no type-hint syntax.
"""
import sys


def main():
    # TODO (M2): load frequent_items.txt into a set.
    for line in sys.stdin:
        # TODO (M2): keep frequent items only, sort them, emit each pair (a < b) with count 1.
        pass


if __name__ == "__main__":
    main()
