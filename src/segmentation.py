"""K-Means customer segmentation with Spark MLlib (M5)."""


def build_user_features(orders, user_item, products):
    """TODO (M5): One row per user: basket size, reorder ratio, order frequency, department mix."""
    pass


def choose_k(features, k_values=(2, 3, 4, 5, 6, 8), seed=42):
    """TODO (M5): Fit K-Means for each k and return silhouette scores to pick k."""
    pass


def fit_segments(features, k, seed=42):
    """TODO (M5): Fit the final K-Means model and return (model, user_id -> segment)."""
    pass
