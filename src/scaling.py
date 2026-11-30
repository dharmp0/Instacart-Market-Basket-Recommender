# AI-assisted: drafted with Claude, reviewed and modified by Dharm Patel.
"""Enlarged copies of the data set for the scalability benchmarks (section 10).

A k-times copy repeats orders and order_products__prior k times. Copy c shifts every
order_id by c * ORDER_ID_OFFSET and every user_id by c * USER_ID_OFFSET, so each copy
is a disjoint population of new users with exactly the same behaviour. Volume grows
k-fold while every distribution (basket size, reorder rate, timing) stays identical,
which is what a runtime vs data size regression needs.
"""

import time

from pyspark.sql import functions as F

from src import config
from src.schemas import load_table

# Max order_id is 3,421,083 and max user_id is 206,209 in the Kaggle data, so these
# offsets cannot collide, and even 5 copies stay far below the int32 limit (2.1e9).
ORDER_ID_OFFSET = 10_000_000
USER_ID_OFFSET = 1_000_000
SCALED_TABLES = ("orders", "order_products__prior")


def scale(df, factor):
    """Return `factor` id-shifted copies of df in one pass.

    Cross joining with a broadcast `factor`-row frame emits every input row `factor`
    times without re-reading the input once per copy.
    """
    copies = F.broadcast(df.sparkSession.range(factor).withColumnRenamed("id", "copy"))
    scaled = df.crossJoin(copies)
    if "order_id" in df.columns:
        scaled = scaled.withColumn(
            "order_id", (F.col("order_id") + F.col("copy") * ORDER_ID_OFFSET).cast("int"))
    if "user_id" in df.columns:
        scaled = scaled.withColumn(
            "user_id", (F.col("user_id") + F.col("copy") * USER_ID_OFFSET).cast("int"))
    return scaled.select(*df.columns)


def path_size_bytes(spark, path):
    """Total bytes under an hdfs:// or file:// path, via the Hadoop FileSystem API."""
    jvm = spark.sparkContext._jvm
    hadoop_path = jvm.org.apache.hadoop.fs.Path(path)
    fs = hadoop_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    return fs.getContentSummary(hadoop_path).getLength()


def make_scaled_copies(spark, factor, mode=None):
    """Write the `factor`-times copy of each scaled table as CSV; return seconds per table."""
    seconds = {}
    for name in SCALED_TABLES:
        started = time.perf_counter()
        (scale(load_table(spark, name), factor)
         .write.mode("overwrite")
         .option("header", "true")
         .csv(config.scaled_table_path(factor, name, mode)))
        seconds[name] = time.perf_counter() - started
    return seconds


def load_scaled(spark, factor, name, mode=None):
    """Read one scaled table back with the same explicit schema as the raw data."""
    if factor == 1:
        return load_table(spark, name)
    return load_table(spark, name, config.scaled_table_path(factor, name, mode))


def profile(spark, factor, mode=None):
    """Row and distinct-id counts used to prove the copies are complete and disjoint."""
    orders = load_scaled(spark, factor, "orders", mode)
    prior = load_scaled(spark, factor, "order_products__prior", mode)
    o = orders.agg(F.count("*").alias("rows"),
                   F.countDistinct("order_id").alias("orders"),
                   F.countDistinct("user_id").alias("users")).first()
    p = prior.agg(F.count("*").alias("rows"),
                  F.countDistinct("order_id").alias("orders")).first()
    return {
        "factor": factor,
        "orders_rows": o["rows"],
        "distinct_order_id": o["orders"],
        "distinct_user_id": o["users"],
        "prior_rows": p["rows"],
        "prior_distinct_order_id": p["orders"],
        "mean_basket_size": p["rows"] / p["orders"],
    }
