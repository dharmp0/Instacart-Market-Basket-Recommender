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
# AI-assisted (M2 functions): drafted with Claude, reviewed and modified by Aatmik Bhagat.

def rule_significance(rules, n_transactions):
    """Chi-square or Fisher exact test per rule from its 2x2 support table.

    rules needs pair_count, antecedent_count and consequent_count (as from
    src.apriori_local.pairs_to_rules). For a rule A -> B over N baskets the table is

                 B         not B
        A        n_ab      n_a - n_ab
        not A    n_b-n_ab  N - n_a - n_b + n_ab

    H0: A and B occur independently (lift = 1). The chi-square statistic is computed for
    all rules at once (vectorised); Fisher's exact test replaces it where any expected cell
    is below 5, the usual rule for when the chi-square approximation breaks down.
    The effect size is the phi coefficient, which, unlike p, does not grow with N.
    Returns a copy of rules with chi2, p_value, test, phi and expected_min columns.
    """
    out = rules.copy()
    n = float(n_transactions)
    a = out["pair_count"].astype(float).values
    b = out["antecedent_count"].astype(float).values - a
    c = out["consequent_count"].astype(float).values - a
    d = n - a - b - c
    row1, row2, col1, col2 = a + b, c + d, a + c, b + d
    denom = row1 * row2 * col1 * col2
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.where(denom > 0, n * (a * d - b * c) ** 2 / denom, 0.0)
        phi = np.where(denom > 0, (a * d - b * c) / np.sqrt(denom), 0.0)
    p = sps.chi2.sf(chi2, 1)
    expected_min = np.minimum.reduce([row1 * col1, row1 * col2, row2 * col1, row2 * col2]) / n
    test = np.where(expected_min < 5, "fisher", "chi2")
    for i in np.where(expected_min < 5)[0]:
        p[i] = sps.fisher_exact([[a[i], b[i]], [c[i], d[i]]])[1]
    out["chi2"], out["p_value"], out["test"] = chi2, p, test
    out["phi"], out["expected_min"] = phi, expected_min
    return out


def benjamini_hochberg(p_values, alpha=0.05):
    """Benjamini-Hochberg adjusted p-values and rejection flags.

    Testing hundreds of rules at alpha 0.05 would pass about 5% of truly independent pairs
    by chance. BH controls the false discovery rate instead: rank the p-values, scale the
    i-th smallest by m / i, then take a running minimum from the largest down so the
    adjusted values stay monotone. Returns (adjusted p-values, reject flags) as arrays in
    the original order.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([]), np.array([], dtype=bool)
    order = np.argsort(p)
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(scaled[::-1])[::-1].clip(max=1.0)
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    return adjusted, adjusted <= alpha


def bootstrap_rule_stability(transactions, rules, n_boot=100, seed=42, min_support=0.01,
                             min_confidence=None):
    """Share of bootstrap resamples in which each rule is found again.

    transactions: list of sets of product_ids (the sample; see apriori_local.read_transactions).
    Each resample draws N baskets with replacement. Rather than copying baskets, it draws how
    many times each basket is picked (a bincount of N random indices) and sums those weights
    over the baskets that contain a rule's items. A rule is "found again" when its pair count
    reaches ceil(min_support * N) and, if given, its confidence reaches min_confidence.
    Rules with stability near 1 are robust; near 0.5 they sit on the support threshold.
    Returns a copy of rules with a stability column.
    """
    rng = np.random.default_rng(seed)
    n = len(transactions)
    min_count = int(np.ceil(min_support * n))
    # basket indices per item, only for items that appear in some rule
    wanted = set(rules["antecedent"]).union(rules["consequent"])
    index = {item: [] for item in wanted}
    for i, basket in enumerate(transactions):
        for item in basket & wanted:
            index[item].append(i)
    index = {item: np.array(ix, dtype=np.int64) for item, ix in index.items()}
    pair_ix = [np.intersect1d(index[a], index[b], assume_unique=True)
               for a, b in zip(rules["antecedent"], rules["consequent"])]
    ante_ix = [index[a] for a in rules["antecedent"]]

    found = np.zeros(len(rules))
    for _ in range(n_boot):
        weights = np.bincount(rng.integers(0, n, n), minlength=n)
        for r in range(len(rules)):
            pair_count = weights[pair_ix[r]].sum()
            ok = pair_count >= min_count
            if ok and min_confidence is not None:
                ok = pair_count / max(weights[ante_ix[r]].sum(), 1) >= min_confidence
            found[r] += ok
    out = rules.copy()
    out["stability"] = found / n_boot
    return out


# M3: benchmark statistics (raw runs come from src.benchmarks)
#
# AI assistance (cited per the CP422 generative AI policy): this M3 code was written with Claude (Anthropic, claude.ai),
# then reviewed, run and tested by Aryan Kakkar (M3).
# The original stub file was scaffolded by GitHub Copilot.

def _cores(setting):
    """Core count from a Spark master string: local[4] -> 4."""
    inside = str(setting).split("[", 1)[-1].rstrip("]")
    return int(inside) if inside.isdigit() else None


def speedup_efficiency(summary, baseline_setting="local[1]"):
    """Speedup and parallel efficiency vs cores from a benchmarks summary.

    summary: one row per setting with setting, n, mean, std (src.benchmarks.summarize).
      speedup     S(p) = T(1) / T(p)
      efficiency  E(p) = S(p) / p            (1.0 = perfect linear scaling)
      serial_fraction  Karp-Flatt e(p) = (1/S - 1/p) / (1 - 1/p)
    Karp-Flatt estimates the share of the work that did not parallelise (Amdahl's serial
    part plus overhead). If it stays flat as p grows, the limit is a fixed serial part
    (driver work, task scheduling); if it grows, overhead grows with the core count.
    The speedup CI uses the delta method on the two run means (log S has variance
    sd1^2/(n1 m1^2) + sdp^2/(np mp^2)), so it reflects run-to-run noise in both timings.
    """
    df = summary.copy()
    df["cores"] = df["setting"].map(_cores)
    df = df.dropna(subset=["cores"]).sort_values("cores").reset_index(drop=True)
    base = df[df["setting"] == baseline_setting]
    if base.empty:
        raise ValueError("baseline setting {} not in summary".format(baseline_setting))
    b = base.iloc[0]
    p = df["cores"].astype(float)
    df["speedup"] = b["mean"] / df["mean"]
    df["efficiency"] = df["speedup"] / p
    with np.errstate(divide="ignore", invalid="ignore"):
        df["serial_fraction"] = np.where(p > 1, (1 / df["speedup"] - 1 / p) / (1 - 1 / p), np.nan)
    log_se = np.sqrt((b["std"] ** 2) / (b["n"] * b["mean"] ** 2)
                     + (df["std"] ** 2) / (df["n"] * df["mean"] ** 2))
    dof = np.maximum(np.minimum(b["n"], df["n"]) - 1, 1)
    t = sps.t.ppf(0.975, dof)
    df["speedup_ci_low"] = df["speedup"] * np.exp(-t * log_se)
    df["speedup_ci_high"] = df["speedup"] * np.exp(t * log_se)
    df.loc[df["setting"] == baseline_setting, ["speedup_ci_low", "speedup_ci_high"]] = 1.0
    return df[["setting", "cores", "n", "mean", "std", "speedup", "speedup_ci_low", "speedup_ci_high",
               "efficiency", "serial_fraction"]]


def speedup_test(baseline_seconds, parallel_seconds, cores):
    """Welch t-test: is the run with `cores` cores faster than one core?

    H0: equal mean runtime. Welch's version does not assume equal variances (a 1-core run
    is usually noisier in absolute seconds). Effect size: the speedup ratio itself, which
    is what matters in practice; with 5 runs per setting p alone says little.
    """
    base = np.asarray(baseline_seconds, dtype=float)
    par = np.asarray(parallel_seconds, dtype=float)
    stat, p = sps.ttest_ind(base, par, equal_var=False, alternative="greater")
    speedup = base.mean() / par.mean()
    return TestResult(
        name="Core scaling: 1 vs {} cores".format(cores),
        hypothesis="mean runtime on 1 core = mean runtime on {} cores".format(cores),
        statistic=float(stat), p_value=float(p), effect_size=float(speedup), effect_label="speedup",
        meaning="{} cores run the job {:.2f}x faster, {:.0%} parallel efficiency".format(
            cores, speedup, speedup / cores),
        n=int(len(base) + len(par)), test="Welch t-test (one-sided)")


# AI-assisted: drafted with Claude, reviewed and modified by Dharm Patel (M1, notebook integration).
def compare_runtimes(baseline_seconds, candidate_seconds, name, baseline_label, candidate_label):
    """Welch t-test: is the candidate setting faster than the baseline (e.g. two join strategies)?

    Same test as speedup_test, for any two settings rather than 1 vs N cores. H0: equal mean
    runtime. Effect size: the speedup baseline mean / candidate mean.
    """
    base = np.asarray(baseline_seconds, dtype=float)
    cand = np.asarray(candidate_seconds, dtype=float)
    stat, p = sps.ttest_ind(base, cand, equal_var=False, alternative="greater")
    speedup = base.mean() / cand.mean()
    return TestResult(
        name=name, hypothesis="mean runtime of {} = mean runtime of {}".format(baseline_label, candidate_label),
        statistic=float(stat), p_value=float(p), effect_size=float(speedup), effect_label="speedup",
        meaning="{} runs {:.2f}x as fast as {} ({:.2f}s vs {:.2f}s on average)".format(
            candidate_label, speedup, baseline_label, cand.mean(), base.mean()),
        n=int(len(base) + len(cand)), test="Welch t-test (one-sided)")


def runtime_regression(sizes, seconds):
    """Linear fit of runtime vs data size, with slope, intercept and R^2.

    sizes and seconds are the raw runs (one point per timed run, not the means), so the
    fit and its p-value reflect run-to-run noise. H0: slope = 0 (runtime does not depend on
    size). Effect size: R^2. A second fit on log-log axes gives the scaling exponent b in
    T ~ size^b: b ~ 1 is linear scaling, b < 1 means fixed overhead dominates at small
    sizes, b > 1 means something grows faster than the data (shuffles, skew, spilling).
    Returns (TestResult, fit dict with slope, intercept, their 95% CIs, r2 and exponent).
    """
    x = np.asarray(sizes, dtype=float)
    y = np.asarray(seconds, dtype=float)
    fit = sps.linregress(x, y)
    t = sps.t.ppf(0.975, len(x) - 2)
    log_fit = sps.linregress(np.log(x), np.log(y))
    info = {
        "slope": fit.slope, "slope_ci_low": fit.slope - t * fit.stderr,
        "slope_ci_high": fit.slope + t * fit.stderr,
        "intercept": fit.intercept, "intercept_ci_low": fit.intercept - t * fit.intercept_stderr,
        "intercept_ci_high": fit.intercept + t * fit.intercept_stderr,
        "r2": fit.rvalue ** 2, "exponent": log_fit.slope,
        "exponent_ci_low": log_fit.slope - t * log_fit.stderr,
        "exponent_ci_high": log_fit.slope + t * log_fit.stderr, "n": len(x),
    }
    result = TestResult(
        name="Runtime vs data size",
        hypothesis="runtime does not change with data size (slope = 0)",
        statistic=float(fit.slope / fit.stderr) if fit.stderr > 0 else float("inf"),
        p_value=float(fit.pvalue), effect_size=float(info["r2"]), effect_label="R^2",
        meaning="each extra unit of data adds {:.2f}s (95% CI {:.2f} to {:.2f}); fixed cost {:.1f}s; "
                "scaling exponent {:.2f} (1 = linear)".format(
                    info["slope"], info["slope_ci_low"], info["slope_ci_high"], info["intercept"],
                    info["exponent"]),
        n=len(x), test="OLS linear regression")
    return result, info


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


# M5: recommender accuracy across customer segments
# AI-assisted (Claude): written by Claude (Anthropic) for Daniel Primandono (M5).

def segment_accuracy_table(frame, value="ap_at_10", n_boot=1000, seed=42):
    """Per segment: users, mean score and a bootstrap 95% CI of the mean."""
    rng = np.random.default_rng(seed)
    rows = {}
    for segment, values in frame.groupby("segment")[value]:
        boot = rng.choice(values.to_numpy(), size=(n_boot, len(values))).mean(axis=1)
        rows[segment] = {"users": len(values), "mean_" + value: values.mean(),
                         "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)}
    return pd.DataFrame(rows).T.rename_axis("segment")


def kruskal_by_segment(frame, value="ap_at_10"):
    """Kruskal-Wallis H test of a per-user score across segments.

    Rank-based, so it suits AP@10 (many zeros, long tail). Effect size epsilon^2 =
    (H - k + 1) / (n - k), the share of rank variance explained by the segment.
    """
    groups = [values.to_numpy() for _, values in frame.groupby("segment")[value]]
    h, p = sps.kruskal(*groups)
    n, k = len(frame), len(groups)
    eps = max((h - k + 1) / (n - k), 0.0)
    size = "large" if eps >= 0.26 else "medium" if eps >= 0.08 else "small" if eps >= 0.01 else "negligible"
    return TestResult(
        name=value + " by customer segment", test="Kruskal-Wallis H",
        hypothesis="the {} distribution is the same in every segment".format(value),
        statistic=float(h), p_value=float(p), effect_size=float(eps), effect_label="epsilon^2 ({})".format(size),
        meaning=("accuracy depends on the kind of shopper" if p < 0.05
                 else "no evidence that accuracy differs between segments"), n=int(n))
