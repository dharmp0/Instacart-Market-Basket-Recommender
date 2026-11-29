# AI-assisted (Claude): written by Claude (Anthropic) for Daniel Primandono (M5).
"""K-Means customer segmentation with Spark MLlib (M5)."""

import matplotlib.pyplot as plt
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.sql import functions as F

from src import config
from src import eda_plots as plots

TABLES = config.RESULTS_DIR / "segments" / config.RUN_MODE
FIGURES = config.RESULTS_DIR / "figures" / "segments" / config.RUN_MODE

# K-Means uses these. With all 21 department shares the silhouette fell to about 0.05
# (most shares are tiny and noisy), so only the four that vary most between users are kept.
# Order count and basket size are right-skewed, so they enter as logs.
CLUSTER_FEATURES = ["log_orders", "log_basket", "reorder_ratio", "days_between",
                    "produce", "snacks", "beverages", "frozen"]
PROFILE = ["n_orders", "basket_size", "reorder_ratio", "days_between", "produce", "snacks", "beverages", "frozen"]


def build_user_features(tables):
    """One row per user from prior orders: behaviour plus the share of purchases per department."""
    prior = tables["orders"].filter("eval_set = 'prior'")
    lines = (tables["order_products__prior"].join(prior.select("order_id", "user_id", "order_number"), "order_id")
             .join(F.broadcast(tables["products"]), "product_id")
             .join(F.broadcast(tables["departments"]), "department_id"))

    orders = prior.groupBy("user_id").agg(F.count("*").alias("n_orders"),
                                          F.avg("days_since_prior_order").alias("days_between"))
    baskets = lines.groupBy("user_id").agg(
        (F.count("*") / F.countDistinct("order_id")).alias("basket_size"),
        # A first order cannot contain a reorder, so the ratio counts from order 2 on.
        F.avg(F.when(F.col("order_number") > 1, F.col("reordered"))).alias("reorder_ratio"),
        *[F.avg((F.col("department") == d).cast("int")).alias(d) for d in ("produce", "snacks", "beverages", "frozen")])

    return (orders.join(baskets, "user_id").na.fill(0)
            .withColumn("log_orders", F.log1p("n_orders"))
            .withColumn("log_basket", F.log1p("basket_size")))


def scale(features):
    """Standardize (mean 0, sd 1) so no feature dominates the distance."""
    return Pipeline(stages=[
        VectorAssembler(inputCols=CLUSTER_FEATURES, outputCol="raw"),
        StandardScaler(inputCol="raw", outputCol="features", withMean=True),
    ]).fit(features).transform(features)


def choose_k(scaled, ks=range(3, 9), seed=42):
    """Silhouette for each k (higher is better), as pandas."""
    evaluator = ClusteringEvaluator(predictionCol="segment")
    rows = []
    for k in ks:
        model = KMeans(k=k, seed=seed, predictionCol="segment").fit(scaled)
        rows.append({"k": k, "silhouette": evaluator.evaluate(model.transform(scaled))})
    return pd.DataFrame(rows)


def fit_segments(scaled, k, seed=42):
    """Final model: user_id -> segment, plus each segment's size and mean features (pandas)."""
    segments = KMeans(k=k, seed=seed, predictionCol="segment").fit(scaled).transform(scaled)
    profile = (segments.groupBy("segment")
               .agg(F.count("*").alias("users"), *[F.avg(c).alias(c) for c in PROFILE])
               .orderBy("segment").toPandas().set_index("segment"))
    return segments.select("user_id", "segment"), profile


def average_precision(recommended, actual, k=10):
    """AP@10 for one user against the products in their test order."""
    actual, hits, total = set(actual), 0, 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in actual:
            hits += 1
            total += hits / rank
    return total / min(len(actual), k) if actual else 0.0


def plot_silhouette(scores, k):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(scores["k"], scores["silhouette"], marker="o", color=plots.BLUE)
    ax.scatter([k], [scores["silhouette"].max()], s=90, color=plots.ORANGE, zorder=3, label="chosen k = {}".format(k))
    ax.set(title="Silhouette score by k", xlabel="k", ylabel="silhouette")
    ax.legend()
    _save(fig, "silhouette_by_k")


def plot_accuracy(table):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(table.index.astype(str), table["mean_ap_at_10"], color=plots.BLUE,
           yerr=[table["mean_ap_at_10"] - table["ci_low"], table["ci_high"] - table["mean_ap_at_10"]], capsize=4)
    ax.set(title="Mean AP@10 by segment (95% bootstrap CI)", xlabel="segment", ylabel="AP@10")
    _save(fig, "accuracy_by_segment")


def save_table(frame, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / (name + ".csv"))


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (name + ".png"), dpi=150, bbox_inches="tight")
