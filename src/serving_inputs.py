# AI-assisted (Claude): written by Claude (Anthropic) for Daniel Primandono (M5).
"""Inputs for sections 8 and 9: the upstream outputs if they exist, else simple stand-ins.

  user_item (M3)  stand-in: purchase counts from prior orders
  rules     (M3)  stand-in: Spark FP-Growth on prior baskets
  user_recs (M4)  stand-in: each user's 10 most-bought past products
"""

from pyspark.ml.fpm import FPGrowth
from pyspark.sql import Window
from pyspark.sql import functions as F

from src import config
from src.schemas import load_table


def load_tables(spark):
    names = ("orders", "order_products__prior", "order_products__train", "products", "aisles", "departments")
    return {name: load_table(spark, name) for name in names}


def _existing(spark, path):
    """Parquet at path, or None. Checks first so a missing path prints no Java stack trace."""
    jpath = spark.sparkContext._jvm.org.apache.hadoop.fs.Path(path)
    if jpath.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration()).exists(jpath):
        return spark.read.parquet(path)
    return None


def _report(name, frame, source):
    print("{:<10} {:<40} {:>10,} rows".format(name, source, frame.count()))
    return frame


def get_inputs(spark, tables):
    """Return (user_item, rules, user_recs), printing where each came from."""
    prior = tables["order_products__prior"].join(
        tables["orders"].filter("eval_set = 'prior'").select("order_id", "user_id"), "order_id")

    user_item = _existing(spark, config.PATHS.curated + "/user_item")
    if user_item is not None:
        _report("user_item", user_item, "section 4 output")
    else:
        user_item = prior.groupBy("user_id", "product_id").agg(F.count("*").cast("int").alias("purchase_count"))
        _report("user_item", user_item.cache(), "STAND-IN (prior purchase counts)")

    rules = _existing(spark, config.PATHS.output + "/rules")
    if rules is not None:
        _report("rules", rules, "section 6 output")
    else:
        baskets = prior.groupBy("order_id").agg(F.collect_set("product_id").alias("items"))
        rules = FPGrowth(itemsCol="items", minSupport=0.0005, minConfidence=0.05).fit(baskets).associationRules
        _report("rules", rules.cache(), "STAND-IN (FP-Growth, support 0.05%)")

    user_recs = _existing(spark, config.PATHS.output + "/user_recs")
    if user_recs is not None:
        if "recommendations" in user_recs.columns:  # raw ALS output: rename to the contract
            user_recs = user_recs.select("user_id", F.expr(
                "transform(recommendations, r -> named_struct('product_id', r.product_id, 'score', r.rating))"
            ).alias("recs"))
        _report("user_recs", user_recs, "section 7 output")
    else:
        rank = F.row_number().over(Window.partitionBy("user_id").orderBy(F.desc("purchase_count"), "product_id"))
        user_recs = (user_item.withColumn("rank", rank).filter("rank <= 10")
                     .groupBy("user_id")
                     .agg(F.sort_array(F.collect_list(F.struct("rank", "product_id", "purchase_count"))).alias("r"))
                     .select("user_id", F.expr("transform(r, x -> named_struct("
                             "'product_id', x.product_id, 'score', cast(x.purchase_count as float)))").alias("recs")))
        _report("user_recs", user_recs.cache(), "STAND-IN (user's top-10 past products)")

    return user_item, rules, user_recs


def products_with_names(tables):
    return (tables["products"].join(F.broadcast(tables["aisles"]), "aisle_id")
            .join(F.broadcast(tables["departments"]), "department_id")
            .select("product_id", F.col("product_name").alias("name"), "aisle", "department"))


def popular_products(user_item, n=20):
    """[(product_id, purchases)] for the n most-bought products (cold-start fallback)."""
    rows = (user_item.groupBy("product_id").agg(F.sum("purchase_count").alias("n"))
            .orderBy(F.desc("n")).limit(n).collect())
    return [(r["product_id"], float(r["n"])) for r in rows]


def test_orders(tables):
    """Each user's last order (eval_set = 'train'): order_id, user_id, items in cart order."""
    orders = tables["orders"].filter("eval_set = 'train'").select("order_id", "user_id")
    return (tables["order_products__train"].join(orders, "order_id")
            .groupBy("order_id", "user_id")
            .agg(F.sort_array(F.collect_list(F.struct("add_to_cart_order", "product_id"))).alias("lines"))
            .select("order_id", "user_id", F.col("lines.product_id").alias("items")))
