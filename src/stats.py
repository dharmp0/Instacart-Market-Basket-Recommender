"""Statistics layer shared by every section.

Every test returns a TestResult so the notebook prints the same five things each time:
hypothesis, test statistic, p-value, effect size and a one-line business meaning.
Spark does the heavy aggregation; these functions receive small pandas frames or arrays.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.stats.contingency import association


@dataclass
class TestResult:
    name: str
    hypothesis: str
    statistic: float
    p_value: float
    effect_size: float
    effect_label: str
    meaning: str
    # Optional extras: sample size, a CI on the effect size, the test used.
    n: int = None
    effect_ci_low: float = None
    effect_ci_high: float = None
    test: str = ""

    def __str__(self):
        ci = ""
        if self.effect_ci_low is not None:
            ci = " (95% CI {:.4g} to {:.4g})".format(self.effect_ci_low, self.effect_ci_high)
        n = ", n = {:,}".format(self.n) if self.n is not None else ""
        return ("{}{}\n  H0: {}\n  statistic = {:.4g}, {}{}, {} = {:.4g}{}\n  Meaning: {}").format(
            self.name, " [{}]".format(self.test) if self.test else "", self.hypothesis, self.statistic,
            format_p(self.p_value), n, self.effect_label, self.effect_size, ci, self.meaning)


def format_p(p):
    """p-value for display. Below ~1e-308 a double underflows to exactly 0, which is not 'p = 0'."""
    return "p < 1e-300" if p == 0 else "p = {:.3g}".format(p)


def results_table(results):
    """All TestResults as one DataFrame (one row per test), for saving and the report."""
    return pd.DataFrame([asdict(r) for r in results])


# M1: EDA statistics
#
# With millions of rows almost any difference is "significant" (p ~ 0), so every test
# below is read through its effect size, which does not grow with n.

def cramers_v_magnitude(v, table_shape):
    """Cohen's label for Cramer's V. The thresholds shrink with min(rows, cols) - 1."""
    dof_star = min(table_shape) - 1
    small, medium, large = (w / np.sqrt(dof_star) for w in (0.1, 0.3, 0.5))
    if v >= large:
        return "large"
    if v >= medium:
        return "medium"
    if v >= small:
        return "small"
    return "negligible"


def gini_coefficient(counts):
    """Gini coefficient of purchase counts: 0 = every product equally popular, 1 = one product takes all.

    Uses the sorted-values form G = sum((2i - n - 1) x_i) / (n sum x), i = 1..n ascending.
    """
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    i = np.arange(1, n + 1)
    return float(((2 * i - n - 1) * x).sum() / (n * x.sum()))


def pareto_curve(counts):
    """Share of products (most popular first) vs cumulative share of purchases.

    Returns the curve and its key points: how much the top 1/5/20% of products sell,
    and what share of the catalog makes up half and 80% of all purchases.
    """
    x = np.sort(np.asarray(counts, dtype=float))[::-1]
    n = len(x)
    curve = pd.DataFrame({"product_share": np.arange(1, n + 1) / n, "purchase_share": np.cumsum(x) / x.sum()})
    share_at = lambda p: float(curve["purchase_share"].iloc[max(int(np.ceil(p * n)) - 1, 0)])
    products_for = lambda q: float(curve["product_share"].iloc[int(np.searchsorted(curve["purchase_share"], q))])
    points = {
        "products": n,
        "never_purchased": int((x == 0).sum()),
        "top_1pct_share": share_at(0.01),
        "top_5pct_share": share_at(0.05),
        "top_20pct_share": share_at(0.20),
        "products_for_50pct": products_for(0.5),
        "products_for_80pct": products_for(0.8),
    }
    return curve, points


def popularity_concentration(counts, n_boot=1000, seed=42):
    """Chi-square goodness of fit against uniform popularity, with the Gini as effect size.

    `counts` has one entry per catalog product, zeros included, because a product nobody
    buys is part of the concentration. The Gini CI comes from resampling products.
    """
    counts = np.asarray(counts, dtype=float)
    chi2, p = sps.chisquare(counts)
    gini = gini_coefficient(counts)
    rng = np.random.default_rng(seed)
    boot = [gini_coefficient(rng.choice(counts, size=len(counts), replace=True)) for _ in range(n_boot)]
    low, high = np.percentile(boot, [2.5, 97.5])
    curve, points = pareto_curve(counts)
    return TestResult(
        name="Product popularity concentration",
        hypothesis="every product in the catalog is equally likely to be purchased",
        statistic=float(chi2), p_value=float(p), effect_size=gini, effect_label="Gini",
        effect_ci_low=float(low), effect_ci_high=float(high), n=int(counts.sum()),
        test="chi-square goodness of fit",
        meaning="the top 20% of products make {:.0%} of purchases and {:.1%} of products make half of them, "
                "so a popularity baseline is strong and personalization matters most in the long tail".format(
                    points["top_20pct_share"], points["products_for_50pct"]),
    ), curve, points


def chi_square_independence(table, name, hypothesis, meaning=""):
    """Chi-square test of independence on a contingency table (pandas, counts).

    Returns the TestResult (effect size Cramer's V) and the adjusted standardized
    residuals (O - E) / sqrt(E (1 - row share) (1 - column share)), which are
    approximately N(0, 1) under H0, so |r| > 2 marks the cells that drive the result.
    """
    observed = table.to_numpy(dtype=float)
    chi2, p, dof, expected = sps.chi2_contingency(observed, correction=False)
    v = float(association(observed.astype(np.int64), method="cramer", correction=False))
    total = observed.sum()
    rows = observed.sum(axis=1, keepdims=True) / total
    cols = observed.sum(axis=0, keepdims=True) / total
    residuals = (observed - expected) / np.sqrt(expected * (1 - rows) * (1 - cols))
    residuals = pd.DataFrame(residuals, index=table.index, columns=table.columns)
    magnitude = cramers_v_magnitude(v, observed.shape)
    return TestResult(
        name=name, hypothesis=hypothesis, statistic=float(chi2), p_value=float(p),
        effect_size=v, effect_label="Cramer's V ({})".format(magnitude), n=int(total),
        test="chi-square independence, dof {}".format(dof), meaning=meaning,
    ), residuals


def chi_square_dow_department(contingency):
    """Order lines by day of week (rows) x department (columns).

    Caveat for the write-up: lines in the same order (and orders of the same user) are
    not independent draws, which makes p even smaller than it should be. That is another
    reason to read the result through V and the residuals, not through p.
    """
    result, residuals = chi_square_independence(
        contingency, "Day of week vs department",
        "the department mix of purchases is the same on every day of the week")
    stacked = residuals.stack()
    top, bottom = stacked.idxmax(), stacked.idxmin()
    result.meaning = ("the department mix changes across days with a {} effect; strongest over-representation "
                      "{} on day {} (r = {:+.0f}), strongest under-representation {} on day {} (r = {:+.0f})").format(
                          cramers_v_magnitude(result.effect_size, contingency.shape), top[1], top[0], stacked.max(),
                          bottom[1], bottom[0], stacked.min())
    return result, residuals


def chi_square_hour_dow(contingency):
    """Orders by day of week (rows) x hour of day (columns): does the daily rhythm change by day?"""
    result, residuals = chi_square_independence(
        contingency, "Hour of day vs day of week",
        "the hour-of-day profile of orders is the same on every day of the week")
    peaks = contingency.idxmax(axis=1)
    result.meaning = "the hourly profile differs by day with a {} effect; the peak hour ranges from {}:00 to {}:00 " \
                     "across days".format(cramers_v_magnitude(result.effect_size, contingency.shape),
                                          peaks.min(), peaks.max())
    return result, residuals


def reorder_vs_days_since_prior(frame):
    """Reorder probability vs days since the previous order.

    `frame` has columns days_since_prior_order, lines, reorders (one row per day value;
    a NaN row = first orders, which cannot contain reorders and is dropped). Returns two
    TestResults and the per-day rates with Wilson 95% intervals (better than the normal
    approximation when a bucket is small or its rate is near 0 or 1).
    """
    from statsmodels.stats.proportion import proportion_confint
    import statsmodels.api as sm

    first_orders = frame[frame["days_since_prior_order"].isna()]
    rates = frame.dropna(subset=["days_since_prior_order"]).sort_values("days_since_prior_order").reset_index(drop=True)
    rates["reorder_rate"] = rates["reorders"] / rates["lines"]
    low, high = proportion_confint(rates["reorders"], rates["lines"], alpha=0.05, method="wilson")
    rates["ci_low"], rates["ci_high"] = low, high

    table = pd.DataFrame({"reordered": rates["reorders"], "not_reordered": rates["lines"] - rates["reorders"]})
    table.index = rates["days_since_prior_order"].astype(int)
    independence, _ = chi_square_independence(
        table, "Reorder vs days since prior order",
        "the reorder probability of an order line does not depend on days since the previous order")

    # Binomial GLM on the grouped counts: same estimate as a logistic regression on every
    # line, without collecting millions of rows. exp(7 * slope) = odds ratio per week.
    exog = sm.add_constant(rates["days_since_prior_order"].to_numpy(dtype=float))
    endog = table[["reordered", "not_reordered"]].to_numpy()
    fit = sm.GLM(endog, exog, family=sm.families.Binomial()).fit()
    slope, (ci_low, ci_high) = fit.params[1], fit.conf_int()[1]
    odds_week = float(np.exp(7 * slope))
    trend = TestResult(
        name="Reorder odds per week since prior order",
        hypothesis="the log-odds of a reorder do not change with days since the previous order (slope = 0)",
        statistic=float(fit.tvalues[1]), p_value=float(fit.pvalues[1]),
        effect_size=odds_week, effect_label="odds ratio per 7 days",
        effect_ci_low=float(np.exp(7 * ci_low)), effect_ci_high=float(np.exp(7 * ci_high)),
        n=int(rates["lines"].sum()), test="binomial GLM (logit), Wald z",
        meaning="each extra week between orders multiplies the odds that an item is a reorder by {:.2f}: "
                "frequent shoppers restock, infrequent ones explore".format(odds_week))
    independence.meaning = "reorder rate falls from {:.0%} (same day) to {:.0%} (30+ days); {} first-order lines " \
                           "excluded".format(rates["reorder_rate"].iloc[0], rates["reorder_rate"].iloc[-1],
                                             "{:,}".format(int(first_orders["lines"].sum())) if len(first_orders) else "no")
    return [independence, trend], rates


def basket_size_summary(sizes, counts):
    """Distribution of items per order from a frequency table (size -> number of orders).

    Summary statistics are frequency-weighted, so millions of baskets never leave Spark
    as individual rows; np.repeat rebuilds them only for scipy's tests.
    """
    sizes = np.asarray(sizes, dtype=float)
    counts = np.asarray(counts, dtype=np.int64)
    values = np.repeat(sizes, counts)
    mean, var = values.mean(), values.var(ddof=1)
    summary = pd.DataFrame([{
        "orders": int(counts.sum()), "mean": mean, "median": float(np.median(values)), "std": np.sqrt(var),
        "skewness": float(sps.skew(values)), "excess_kurtosis": float(sps.kurtosis(values)),
        "min": values.min(), "p25": np.percentile(values, 25), "p75": np.percentile(values, 75),
        "p90": np.percentile(values, 90), "p99": np.percentile(values, 99), "max": values.max(),
        "dispersion_index": var / mean,
    }])
    z, p_skew = sps.skewtest(values)
    skew = TestResult(
        name="Basket size symmetry", hypothesis="basket sizes are symmetric around the mean (skewness = 0)",
        statistic=float(z), p_value=float(p_skew), effect_size=float(summary["skewness"].iloc[0]),
        effect_label="skewness", n=len(values), test="D'Agostino skewness test",
        meaning="mean {:.1f} > median {:.0f}: a long tail of large stock-up baskets pulls the mean up, so the median "
                "is the typical basket".format(mean, summary["median"].iloc[0]))
    # Under a Poisson model var = mean, and (n - 1) var / mean ~ chi-square(n - 1).
    statistic = (len(values) - 1) * var / mean
    dispersion = TestResult(
        name="Basket size overdispersion", hypothesis="basket sizes follow a Poisson distribution (variance = mean)",
        statistic=float(statistic), p_value=float(sps.chi2.sf(statistic, len(values) - 1)),
        effect_size=float(var / mean), effect_label="dispersion index (var / mean)", n=len(values),
        test="Poisson dispersion test",
        meaning="variance is {:.1f}x the mean: shoppers differ far more than a single-rate model allows, so "
                "per-user models beat one global basket size".format(var / mean))
    return summary, [skew, dispersion]


# M2: association rule significance

def rule_significance(rules, n_transactions):
    """TODO (M2): Chi-square or Fisher exact test per rule from its 2x2 support table."""
    pass


def benjamini_hochberg(p_values, alpha=0.05):
    """TODO (M2): Benjamini-Hochberg adjusted p-values and rejection flags."""
    pass


def bootstrap_rule_stability(transactions, rules, n_boot=100, seed=42):
    """TODO (M2): Share of bootstrap resamples in which each rule is found again."""
    pass


# M3: benchmark statistics (raw runs come from src.benchmarks)

def speedup_efficiency(summary, baseline_setting="local[1]"):
    """TODO (M3): Speedup and parallel efficiency vs cores from a benchmarks summary."""
    pass


def runtime_regression(sizes, seconds):
    """TODO (M3): Linear fit of runtime vs data size, with slope, intercept and R^2."""
    pass


# M4: recommender evaluation statistics

def bootstrap_ci(values, n_boot=1000, level=0.95, seed=42):
    """Bootstrap percentile CI of a per-user metric mean (e.g. MAP@10)."""
    
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)

    means = np.array([rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)])
    alpha = (1 - level) / 2
    low, high = np.percentile(means, [100 * alpha, 100 *(1 - alpha)])
    
    return float(values.mean()), float(low), float(high)

# AI-assisted: drafted with Claude, reviewed and modified by Jaiden
def paired_wilcoxon(model_scores, baseline_scores, name="Model vs baseline", metric="MAP@10"):
    """Paired Wilcoxon signed-rank test of per-user metrics vs a baseline."""
    #model scores - baseline scores, drop differences of 0 since they dont impact which model is better
    diff = np.asarray(model_scores, dtype=float) - np.asarray(baseline_scores, dtype=float)
    n_users = len(diff)
    diff = diff[diff != 0]
    if len(diff) == 0:
        raise ValueError("all paired scores are identical, so the test is undefined")

    #using wilcoxon test from scipy.stats, which returns the test statistic and p-value
    res = sps.wilcoxon(diff) 
    ranks = sps.rankdata(np.abs(diff))
    w_plus, w_minus = ranks[diff > 0].sum(), ranks[diff < 0].sum()

    r = float((w_plus - w_minus) / (w_plus + w_minus)) #effect size
    magnitude = "negligible" if abs(r) < 0.1 else "small" if abs(r) < 0.3 else "medium" if abs(r) < 0.5 else "large"
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    better = "better" if r > 0 else "worse"
    return TestResult(
        name=name,
        hypothesis="the model and the baseline have the same distribution of per-user {}".format(metric),
        statistic=float(res.statistic), p_value=float(res.pvalue), effect_size=r,
        effect_label="rank-biserial r ({})".format(magnitude), n=n_users,
        test="paired Wilcoxon signed-rank",
        meaning="across paired users the model scores higher for {:,}, lower for {:,}, and ties for {:,}; "
        "rank-weighted, it is {} the baseline".format(wins, losses, n_users - len(diff),
        "ahead of" if r > 0 else "behind" if r < 0 else "level with")
    )