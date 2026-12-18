import numpy as np
import pandas as pd
import pytest
from ril.analysis import correlations, anomalies, welch_test, cluster


def test_correlations():
    result = correlations(pd.DataFrame({"a": [1,2,3,np.nan], "b": [3,2,1,5], "c": [1,1,1,1]}))
    assert result.iloc[0].pearson_r == pytest.approx(-1)
    assert result.iloc[0].n == 3
    assert np.isnan(result.iloc[1].pearson_r)


def test_anomalies():
    flagged, low, high = anomalies(pd.Series([1,2,2,3,3,4,100]))
    assert flagged.tolist() == [100]
    with pytest.raises(ValueError):
        anomalies(pd.Series([1,1,1,1]))


def test_welch():
    data = pd.DataFrame({"v": [1,2,3,5,6,7], "g": ["a"]*3+["b"]*3})
    result = welch_test(data, "v", "g", "a", "b")
    assert result["mean_difference"] == -4
    assert 0 < result["p"] < 0.05
    with pytest.raises(ValueError):
        welch_test(data, "v", "g", "a", "a")


def test_cluster():
    data = pd.DataFrame({"x": [0,1,10,11], "y": [0,1,10,11]})
    labels = cluster(data, ["x","y"], 2)
    assert labels.iloc[0] == labels.iloc[1]
    assert labels.iloc[0] != labels.iloc[3]
    with pytest.raises(ValueError):
        cluster(data, ["x","y"], 5)
