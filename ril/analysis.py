"""Exploratory statistical methods."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.cluster.vq import whiten
from scipy.spatial.distance import pdist


def numeric_data(frame):
    return frame.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)


def correlations(frame):
    data = numeric_data(frame)
    rows = []
    for i, a in enumerate(data.columns):
        for b in data.columns[i + 1:]:
            pair = data[[a, b]].dropna()
            r = pair[a].corr(pair[b]) if len(pair) >= 3 and pair.nunique().min() > 1 else np.nan
            rows.append((a, b, len(pair), r))
    return pd.DataFrame(rows, columns=["x", "y", "n", "pearson_r"])


def anomalies(series, threshold=1.5):
    """Flag observations outside Tukey's interquartile fences."""
    if threshold <= 0:
        raise ValueError("Threshold must be positive.")
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = values.dropna()
    if len(clean) < 4:
        raise ValueError("At least four finite values are required.")
    q1, q3 = clean.quantile([0.25, 0.75])
    if q3 == q1:
        raise ValueError("The interquartile range is zero.")
    low, high = q1 - threshold * (q3 - q1), q3 + threshold * (q3 - q1)
    return values[(values < low) | (values > high)], float(low), float(high)


def welch_test(frame, value, group, first, second):
    """Compare two independent groups using Welch's t test."""
    if first == second:
        raise ValueError("Choose two different groups.")
    values = pd.to_numeric(frame[value], errors="coerce").replace([np.inf, -np.inf], np.nan)
    a = values[frame[group] == first].dropna()
    b = values[frame[group] == second].dropna()
    if min(len(a), len(b)) < 2:
        raise ValueError("Each group needs at least two finite values.")
    if a.var() == 0 and b.var() == 0:
        raise ValueError("Both groups have zero variance.")
    result = stats.ttest_ind(a, b, equal_var=False)
    return {"n_a": len(a), "n_b": len(b), "mean_difference": float(a.mean() - b.mean()),
            "t": float(result.statistic), "p": float(result.pvalue)}


def cluster(frame, columns, k):
    """Standardize complete rows and apply deterministic Ward clustering."""
    if len(columns) < 2:
        raise ValueError("Choose at least two numeric columns.")
    data = numeric_data(frame)[columns].dropna()
    if not 2 <= k < len(data):
        raise ValueError("Need more complete rows than clusters.")
    scale = data.std(ddof=0)
    if (scale == 0).any():
        raise ValueError("Remove constant columns before clustering.")
    scaled = (data - data.mean()) / scale
    tree = linkage(pdist(scaled.to_numpy()), method="ward")
    labels = fcluster(tree, t=k, criterion="maxclust")
    return pd.Series(labels, index=data.index, name="cluster")
