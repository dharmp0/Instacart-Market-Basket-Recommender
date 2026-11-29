# AI assistance (cited per the CP422 generative AI policy): this M3 code was written with Claude (Anthropic, claude.ai), then reviewed, run and tested by Aryan Kakkar (M3). The original stub file was scaffolded by GitHub Copilot.
"""Spark cleaning and basket-building helpers for the CP422 project (M3).

Outputs are the shared data contracts, written as Parquet under config.PATHS.curated
(except transactions.txt, which is plain text for Hadoop Streaming).

Every function takes and returns Spark DataFrames, so nothing large ever reaches the
driver. Cleaning reports (rows in, rows out, reason dropped) are returned alongside the
data so the notebook can print them as evidence.
"""

from pyspark.sql import functions as F


def clean_orders(orders):
    """Clean and normalize the orders table.

    Rules:
      * order_id and user_id must be present (they are the join keys of every contract);
      * one row per order_id (the Kaggle file has none duplicated, but a re-run of an
        upload or a scaled copy could; dropDuplicates makes the contract safe either way);
      * eval_set is trimmed and lower-cased, and must be prior, train or test;
      * order_dow in 0..6, order_hour_of_day in 0..23;
      * days_since_prior_order in 0..30 (Instacart caps it at 30) or null.

    days_since_prior_order is null on each user's first order; that null is meaningful
    (no previous order), so it is kept rather than filled with 0, which would wrongly
    say "reordered the same day".

    Returns (clean_df, report) where report is a list of (rule, rows_removed) pairs.
    """
    report = []
    df = orders.withColumn("eval_set", F.lower(F.trim(F.col("eval_set"))))
    rules = [
        ("missing order_id or user_id", F.col("order_id").isNotNull() & F.col("user_id").isNotNull()),
        ("unknown eval_set", F.col("eval_set").isin("prior", "train", "test")),
        ("order_dow outside 0-6", F.col("order_dow").between(0, 6)),
        ("order_hour_of_day outside 0-23", F.col("order_hour_of_day").between(0, 23)),
        ("days_since_prior_order outside 0-30",
         F.col("days_since_prior_order").isNull() | F.col("days_since_prior_order").between(0, 30)),
    ]

    # One aggregation pass counts every rule's failures, instead of one count per rule.
    counts = df.agg(F.count("*").alias("rows"),
                    *[F.sum(F.when(~F.coalesce(cond, F.lit(False)), 1).otherwise(0)).alias("r{}".format(i))
                      for i, (_, cond) in enumerate(rules)]).first()
    for i, (rule, cond) in enumerate(rules):
        report.append((rule, int(counts["r{}".format(i)] or 0)))
        df = df.filter(F.coalesce(cond, F.lit(False)))

    # Rules are applied in order, so a row failing two rules is counted under each but
    # removed once; the final row count in the notebook is the authoritative total.
    valid = df.agg(F.count("*").alias("rows"), F.countDistinct("order_id").alias("ids")).first()
    report.append(("duplicate order_id", int(valid["rows"] - valid["ids"])))
    df = df.dropDuplicates(["order_id"])

    df = df.select(
        F.col("order_id").cast("int"),
        F.col("user_id").cast("int"),
        "eval_set",
        F.col("order_number").cast("int"),
        F.col("order_dow").cast("int"),
        F.col("order_hour_of_day").cast("int"),
        F.col("days_since_prior_order").cast("double"),
    )
    return df, report


def build_baskets(order_products, orders):
    """Build the `baskets` contract from PRIOR orders only.

    Schema: order_id int, user_id int, items array<int> (collect_set of product_id).

    Only eval_set = 'prior' orders are used: the train orders are the hold-out that M4
    evaluates the recommender on, so mining rules or training on them would leak the
    answers. collect_set removes a product listed twice in one order (Apriori counts an
    item once per basket), and array_sort makes the item order deterministic so
    transactions.txt is byte-identical across runs.
    """
    prior_orders = orders.filter(F.col("eval_set") == "prior").select("order_id", "user_id")
    lines = order_products.filter(F.col("order_id").isNotNull() & F.col("product_id").isNotNull())
    return (lines.join(prior_orders, "order_id")
            .groupBy("order_id", "user_id")
            .agg(F.array_sort(F.collect_set(F.col("product_id").cast("int"))).alias("items"))
            .select(F.col("order_id").cast("int"), F.col("user_id").cast("int"), "items"))


def build_user_item(order_products, orders):
    """Build the `user_item` contract for ALS and segmentation.

    Schema: user_id int, product_id int, purchase_count int (prior orders only).

    purchase_count is the number of distinct prior orders in which the user bought the
    product. It is the implicit-feedback strength ALS (implicitPrefs=True) uses as its
    confidence, so a product bought in 20 orders counts more than one bought once.
    """
    prior_orders = orders.filter(F.col("eval_set") == "prior").select("order_id", "user_id")
    lines = (order_products
             .filter(F.col("order_id").isNotNull() & F.col("product_id").isNotNull())
             .select("order_id", "product_id")
             .dropDuplicates(["order_id", "product_id"]))
    return (lines.join(prior_orders, "order_id")
            .groupBy("user_id", "product_id")
            .agg(F.count("*").cast("int").alias("purchase_count"))
            .select(F.col("user_id").cast("int"), F.col("product_id").cast("int"), "purchase_count"))


def export_transactions(baskets, output_path, single_file=False):
    """Write `transactions.txt` for MapReduce Apriori (M2).

    One order per line, product_ids separated by single spaces, no header.

    Spark writes output_path as a folder of part-* files. Hadoop Streaming takes that
    folder directly as -input (it reads every part file), so on HDFS the files stay
    parallel. single_file=True coalesces to one part file, which is handy for the local
    `cat | mapper | sort | reducer` fallback; at sample size that costs nothing.
    """
    lines = baskets.select(F.concat_ws(" ", F.col("items").cast("array<string>")).alias("value"))
    if single_file:
        lines = lines.coalesce(1)
    lines.write.mode("overwrite").text(output_path)
    return output_path


def write_contract(df, path):
    """Write one Parquet contract (overwrite) and return its path."""
    df.write.mode("overwrite").parquet(path)
    return path
