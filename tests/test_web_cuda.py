from ril.literature import web_positions
from ril.literature_web import web_figure
from ril.training import cuda_backend, train
import pandas as pd
import pytest


def test_web_positions_and_strings():
    records = [{"title": "Plant growth water", "doi": "a", "year": 2020, "references": ["b"]},
               {"title": "Plant growth soil", "doi": "b", "year": 2021, "references": []}]
    assert len(web_positions(records)) == 2
    figure = web_figure(records)
    assert len(figure.data) == 2
    assert len(figure.data[-1].x) == 2


def test_cuda_training_if_available(tmp_path):
    if cuda_backend() is None:
        pytest.skip("CUDA unavailable")
    path = tmp_path / "data.csv"
    pd.DataFrame({"x": [1,2,3,9,10,11], "y": [1,2,3,9,10,11]}).to_csv(path, index=False)
    result = train(path, ["x", "y"], 2, 3, "cuda")
    assert result["device"] == "cuda"
    assert sum(result["counts"]) == 6
