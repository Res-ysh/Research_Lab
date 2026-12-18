import numpy as np
import pandas as pd
import pytest
from ril.training import train
from ril.workflow import workflow_figure, STAGES


def test_streaming_training(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"x": [0, 1, 10, 11, 0, 1, 10, 11], "y": [0, 1, 10, 11, 0, 1, 10, 11]}).to_csv(path, index=False)
    model = train(path, ["x", "y"], 2, 4, "cpu")
    assert model["device"] == "cpu"
    assert model["rows_available"] == 8
    assert sum(model["counts"]) == 8
    assert np.isfinite(model["centers"]).all()
    with pytest.raises(ValueError):
        train(path, ["x"], 2, 4, "cpu")


def test_workflow():
    figure = workflow_figure(2)
    assert len(figure.data) == 2
    assert len(figure.data[1].x) == len(STAGES)
