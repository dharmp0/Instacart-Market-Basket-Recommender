"""Statistics layer shared by every section.

Every test returns a TestResult so the notebook prints the same five things each time:
hypothesis, test statistic, p-value, effect size and a one-line business meaning.
Spark does the heavy aggregation; these functions receive small pandas frames or arrays.
"""

from dataclasses import dataclass


@dataclass
class TestResult:
    name: str
    hypothesis: str
    statistic: float
    p_value: float
    effect_size: float
    effect_label: str
    meaning: str

    def __str__(self):
        return ("{name}\n  H0: {hypothesis}\n  statistic = {statistic:.4g}, p = {p_value:.3g}, "
                "{effect_label} = {effect_size:.4g}\n  Meaning: {meaning}").format(**self.__dict__)


# M1: EDA statistics

def gini_coefficient(counts):
    """TODO (M1): Gini coefficient of product purchase counts (popularity concentration)."""
    pass


def pareto_curve(counts):
    """TODO (M1): Cumulative share of purchases vs share of products, for the Pareto plot."""
    pass


def chi_square_dow_department(contingency):
    """TODO (M1): Chi-square test of order_dow vs department, with Cramer's V as effect size."""
    pass


def reorder_vs_days_since_prior(frame):
    """TODO (M1): Reorder probability vs days_since_prior_order (trend test and effect size)."""
    pass


def basket_size_summary(sizes):
    """TODO (M1): Basket size distribution summary (mean, median, std, skew, quantiles)."""
    pass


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
    """TODO (M4): Bootstrap percentile CI of a per-user metric mean (e.g. MAP@10)."""
    pass


def paired_wilcoxon(model_scores, baseline_scores):
    """TODO (M4): Paired Wilcoxon signed-rank test of per-user metrics vs a baseline."""
    pass
