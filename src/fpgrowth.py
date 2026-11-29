# AI assistance (cited per the CP422 generative AI policy): this M3 code was written with Claude (Anthropic, claude.ai), then reviewed, run and tested by Aryan Kakkar (M3). The original stub file was scaffolded by GitHub Copilot.
"""Spark FP-Growth helpers for the CP422 project (M3).

FP-Growth and M2's MapReduce Apriori mine the same thing in two different ways:
Apriori makes one pass per itemset size and prunes candidates between passes, while
FP-Growth compresses every basket into a prefix tree once and mines it without
generating candidates. On the same baskets and the same minimum support count they must
find exactly the same frequent items and pairs, which cross_check_apriori verifies.
"""

import math

import pandas as pd
from pyspark.ml.fpm import FPGrowth
from pyspark.sql import functions as F


def min_support_count(min_support, n_baskets):
    """Absolute basket count for a fractional support: ceil(min_support * N).

    Spark FP-Growth and M2's run_apriori.sh both round up, so a support of 1% on 157,899
    baskets means "in at least 1,579 baskets" in both implementations.
    """
    return int(math.ceil(min_support * n_baskets))


def run_fp_growth(baskets, min_support=0.01, min_confidence=0.2, num_partitions=None):
    """Fit Spark FP-Growth and return frequent itemsets and association rules.

    baskets: the `baskets` contract (items array<int>, already de-duplicated per order).
    Returns (itemsets, rules, model):
      itemsets  items array<int>, freq long, size int
      rules     antecedent array<int>, consequent array<int>, support, confidence, lift
                (the `rules` contract consumed by M5)
    Spark computes rule support as freq(antecedent + consequent) / N.
    """
    fp = FPGrowth(itemsCol="items", minSupport=min_support, minConfidence=min_confidence)
    if num_partitions:
        fp = fp.setNumPartitions(num_partitions)
    model = fp.fit(baskets.select("items"))
    itemsets = model.freqItemsets.withColumn("size", F.size("items"))
    rules = model.associationRules.select(
        F.col("antecedent").cast("array<int>"),
        F.col("consequent").cast("array<int>"),
        F.col("support").cast("double"),
        F.col("confidence").cast("double"),
        F.col("lift").cast("double"),
    )
    return itemsets, rules, model


def itemsets_to_pandas(itemsets, max_size=2):
    """Frequent items and pairs as small pandas frames shaped like M2's Apriori output.

    items: product_id, count.  pairs: a, b, count with a < b (Apriori's key order).
    """
    small = itemsets.filter(F.col("size") <= max_size).select("items", "freq").toPandas()
    singles = small[small["items"].map(len) == 1]
    doubles = small[small["items"].map(len) == 2]
    items = pd.DataFrame({"product_id": singles["items"].map(lambda x: int(x[0])),
                          "count": singles["freq"].astype(int)})
    pairs = pd.DataFrame({"a": doubles["items"].map(lambda x: int(min(x))),
                          "b": doubles["items"].map(lambda x: int(max(x))),
                          "count": doubles["freq"].astype(int)})
    return items.reset_index(drop=True), pairs.reset_index(drop=True)


def cross_check_apriori(fp_items, fp_pairs, ap_items, ap_pairs):
    """Compare FP-Growth and Apriori frequent items and pairs.

    Both inputs are pandas frames (product_id, count) and (a, b, count). The two
    algorithms are exact, so on the same baskets and threshold the sets must be equal
    and every shared itemset must have the same basket count. Returns a one-row-per-level
    summary: counts found by each, overlap (Jaccard), only-in-one, and count mismatches.
    """
    rows = []
    for level, fp, ap, keys in (("items", fp_items, ap_items, ["product_id"]),
                                ("pairs", fp_pairs, ap_pairs, ["a", "b"])):
        merged = fp.merge(ap, on=keys, how="outer", suffixes=("_fp", "_ap"), indicator=True)
        both = merged[merged["_merge"] == "both"]
        union = len(merged)
        rows.append({
            "level": level,
            "fp_growth": len(fp),
            "apriori": len(ap),
            "in_both": len(both),
            "only_fp_growth": int((merged["_merge"] == "left_only").sum()),
            "only_apriori": int((merged["_merge"] == "right_only").sum()),
            "jaccard": len(both) / union if union else 1.0,
            "count_mismatches": int((both["count_fp"] != both["count_ap"]).sum()),
        })
    summary = pd.DataFrame(rows)
    summary["identical"] = ((summary["only_fp_growth"] == 0) & (summary["only_apriori"] == 0)
                            & (summary["count_mismatches"] == 0))
    return summary


def name_rules(rules_pdf, products_pdf, top=15):
    """Readable top rules: product names instead of ids, sorted by lift (small pandas)."""
    names = products_pdf.set_index("product_id")["product_name"]

    def label(ids):
        return " + ".join(str(names.get(int(i), i)) for i in ids)

    out = rules_pdf.sort_values(["lift", "confidence"], ascending=False).head(top).copy()
    out["if_cart_has"] = out["antecedent"].map(label)
    out["recommend"] = out["consequent"].map(label)
    return out[["if_cart_has", "recommend", "support", "confidence", "lift"]].reset_index(drop=True)
