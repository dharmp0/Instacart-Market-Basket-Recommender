# AI-assisted: drafted with Claude, reviewed and modified by Dharm Patel.
"""Figures for the section 3 EDA (M1): one function per exploration query or test.

Each function takes the small pandas result the notebook already computed, draws one
figure, saves it to results/figures/eda/<mode>/<name>.png for the report and returns it
for inline display. One visual system throughout: a single blue for one series, a
light-to-dark blue ramp for magnitude (heatmaps) and blue <-> red around a gray zero for
signed residuals, so colour always means the same thing across the section.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src import config

FIGURE_DIR = config.RESULTS_DIR / "figures" / "eda" / config.RUN_MODE

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_red", ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2a7a6", "#e34948", "#a32a2a"])
# Instacart does not document which day order_dow 0 is; the data is only labelled 0-6.
DOW_LABEL = "order_dow (0-6, as coded by Instacart)"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_SECONDARY, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "font.size": 10, "legend.frameon": False,
})

thousands = FuncFormatter(lambda v, _: "{:,.0f}".format(v))


def save(fig, name):
    """Save a figure as PNG (dpi 150, the report's print resolution) and return it."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "{}.png".format(name), dpi=150, bbox_inches="tight")
    return fig


def _subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=INK_SECONDARY, va="bottom")


def pareto(curve, points, gini):
    """Lorenz-style Pareto curve: catalog share (most popular first) vs purchase share."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    # A few thousand points draw the same curve as 50K and keep the PNG small.
    step = max(len(curve) // 4000, 1)
    sampled = curve.iloc[::step]
    ax.plot(sampled["product_share"], sampled["purchase_share"], color=BLUE, linewidth=2)
    ax.plot([0, 1], [0, 1], color=INK_SECONDARY, linewidth=1, linestyle="--")
    ax.text(0.55, 0.45, "equal popularity", color=INK_SECONDARY, fontsize=9, rotation=33)
    x80 = points["products_for_80pct"]
    ax.plot([x80, x80, 0], [0, 0.8, 0.8], color=INK_SECONDARY, linewidth=0.8, linestyle=":")
    ax.annotate("{:.1%} of products\nmake 80% of purchases".format(x80), (x80, 0.8), xytext=(x80 + 0.08, 0.62),
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK_SECONDARY, linewidth=0.8))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="share of catalog (most popular first)",
           ylabel="cumulative share of purchases")
    ax.set_title("Product popularity is highly concentrated", pad=22)
    _subtitle(ax, "Gini = {:.3f} over {:,} products ({:,} never purchased)".format(
        gini, points["products"], points["never_purchased"]))
    return save(fig, "pareto_curve")


def top_products(df, n=20):
    """Horizontal bars of the top products by number of orders, labelled with reorder rate."""
    df = df.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(df["product_name"], df["orders"], color=BLUE, height=0.7)
    for bar, rate in zip(bars, df["reorder_rate"]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, "  {:.0%} reordered".format(rate),
                va="center", fontsize=8, color=INK_SECONDARY)
    ax.xaxis.set_major_formatter(thousands)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, df["orders"].max() * 1.25)
    ax.set_xlabel("orders containing the product")
    ax.set_title("Top {} products by order count".format(n), pad=22)
    leader = df["department"].value_counts()
    _subtitle(ax, "{} of the top {} are {}; label = share of its purchases that were reorders".format(
        leader.iloc[0], len(df), leader.index[0]))
    return save(fig, "q1_top_products")


def reorder_by_department(df, overall_rate):
    """Departments sorted by reorder rate, with the overall rate as a reference line."""
    df = df.sort_values("reorder_rate")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(df["department"], df["reorder_rate"], color=BLUE, height=0.7)
    ax.axvline(overall_rate, color=INK, linewidth=1, linestyle="--")
    ax.text(overall_rate, len(df) - 0.4, " overall {:.1%}".format(overall_rate), fontsize=9, color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("reorder rate (share of order lines that are reorders)")
    ax.set_title("Reorder rate by department", pad=22)
    _subtitle(ax, "Highest: {} ({:.0%}); lowest: {} ({:.0%})".format(
        df["department"].iloc[-1], df["reorder_rate"].iloc[-1], df["department"].iloc[0], df["reorder_rate"].iloc[0]))
    return save(fig, "q2_reorder_by_department")


def hour_dow_heatmap(df):
    """Orders per (order_dow, hour) cell, light = few, dark = many."""
    grid = df.pivot(index="order_dow", columns="order_hour_of_day", values="orders").fillna(0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    mesh = ax.imshow(grid.to_numpy(), aspect="auto", cmap=SEQUENTIAL)
    ax.set_xticks(range(24), labels=[str(h) for h in grid.columns])
    ax.set_yticks(range(len(grid)), labels=[str(d) for d in grid.index])
    ax.grid(False)
    ax.set(xlabel="hour of day", ylabel=DOW_LABEL)
    bar = fig.colorbar(mesh, ax=ax, pad=0.01, format=thousands)
    bar.set_label("orders", color=INK_SECONDARY)
    bar.outline.set_visible(False)
    ax.set_title("When people order: hour of day x day of week", pad=22)
    by_day = grid.sum(axis=1).sort_values(ascending=False)
    _subtitle(ax, "Busiest hour overall {}:00; busiest days {} and {} ({:.0%} of orders together)".format(
        grid.sum(axis=0).idxmax(), by_day.index[0], by_day.index[1], by_day.iloc[:2].sum() / by_day.sum()))
    return save(fig, "q3_orders_by_hour_dow")


def basket_size(df, summary):
    """Number of orders by basket size, cut at the 99th percentile, with mean and median."""
    s = summary.iloc[0]
    cut = df[df["basket_size"] <= s["p99"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(cut["basket_size"], cut["orders"], color=BLUE, width=0.8)
    # Median label to the left of its line, mean to the right, so they never overlap.
    top = ax.get_ylim()[1] * 0.95
    for value, label, style, align in ((s["median"], "median {:.0f} ", "-", "right"),
                                       (s["mean"], " mean {:.1f}", "--", "left")):
        ax.axvline(value, color=INK, linewidth=1, linestyle=style)
        ax.text(value, top, label.format(value), fontsize=9, color=INK, ha=align)
    ax.yaxis.set_major_formatter(thousands)
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="items in the order (shown up to the 99th percentile, {:.0f})".format(s["p99"]),
           ylabel="orders")
    ax.set_title("Basket size is right-skewed", pad=22)
    _subtitle(ax, "skewness {:.2f}, variance {:.1f}x the mean, max {:.0f} items".format(
        s["skewness"], s["dispersion_index"], s["max"]))
    return save(fig, "q4_basket_size")


def days_since_prior(df):
    """Orders by days since the previous order; the 7/14/30 day spikes are annotated."""
    df = df.dropna(subset=["days_since_prior_order"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(df["days_since_prior_order"], df["orders"], color=BLUE, width=0.8)
    for day, label in ((7, "weekly"), (14, "two weeks"), (30, "30 = 30 or more\n(capped)")):
        height = df.loc[df["days_since_prior_order"] == day, "orders"]
        if len(height):
            ax.annotate(label, (day, height.iloc[0]), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=8, color=INK)
    ax.yaxis.set_major_formatter(thousands)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, df["orders"].max() * 1.18)
    ax.set(xlabel="days since the previous order", ylabel="orders")
    ax.set_title("Reorder cycles: weekly rhythm and a capped tail", pad=22)
    _subtitle(ax, "First orders have no previous order and are excluded")
    return save(fig, "q5_days_since_prior")


def orders_per_user(df):
    """Users by number of orders (log scale: the tail spans three orders of magnitude)."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(df["orders_per_user"], df["users"], color=BLUE, width=0.8)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(thousands)
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="orders per user (Instacart keeps each user's 4 to 100 most recent orders)",
           ylabel="users (log scale)")
    ax.set_title("Orders per user", pad=22)
    users = np.repeat(df["orders_per_user"].to_numpy(), df["users"].to_numpy())
    _subtitle(ax, "Median user has {:.0f} orders; {:.1%} sit at the dataset's cap of 100".format(
        np.median(users), (users == 100).mean()))
    return save(fig, "q6_orders_per_user")


def residual_heatmap(residuals, title, name, ylabel=DOW_LABEL):
    """Adjusted standardized residuals: red = more than expected under independence, blue = fewer."""
    values = residuals.to_numpy(dtype=float)
    limit = np.nanmax(np.abs(values))
    fig, ax = plt.subplots(figsize=(max(8, 0.45 * values.shape[1] + 2), 3.8))
    mesh = ax.imshow(values, aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit))
    ax.set_xticks(range(values.shape[1]), labels=[str(c) for c in residuals.columns], rotation=60, ha="right")
    ax.set_yticks(range(values.shape[0]), labels=[str(r) for r in residuals.index])
    ax.grid(False)
    ax.set_ylabel(ylabel)
    bar = fig.colorbar(mesh, ax=ax, pad=0.01)
    bar.set_label("standardized residual", color=INK_SECONDARY)
    bar.outline.set_visible(False)
    ax.set_title(title, pad=22)
    _subtitle(ax, "|residual| > 2 = cell differs from independence; colour scale symmetric around 0")
    return save(fig, name)


def reorder_vs_days(rates):
    """Reorder rate per days-since-prior bucket with its Wilson 95% interval as a band."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = rates["days_since_prior_order"]
    ax.fill_between(x, rates["ci_low"], rates["ci_high"], color=BLUE, alpha=0.2, linewidth=0)
    ax.plot(x, rates["reorder_rate"], color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(xlabel="days since the previous order", ylabel="reorder rate of order lines")
    ax.set_title("The longer the gap, the fewer reorders", pad=22)
    _subtitle(ax, "Band = Wilson 95% CI per day; smallest day has {:,} order lines".format(int(rates["lines"].min())))
    return save(fig, "reorder_vs_days_since_prior")
