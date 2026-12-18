import pandas as pd
import pytest

from ril.data import MAX_BYTES, load_csv, profile


def test_profile_and_duplicates():
    data = load_csv(b"x,label\n1,a\n1,a\n,b\n")
    summary = profile(data).set_index("column")
    assert len(data) == 3
    assert data.duplicated().sum() == 1
    assert summary.loc["x", "missing"] == 1
    assert summary.loc["label", "unique"] == 2
    assert summary.loc["x", "missing_fraction"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("content", [b"", b"x\n", b"\xff", b'x\n"unterminated', b"x" * (MAX_BYTES + 1)])
def test_invalid_csv(content):
    with pytest.raises(ValueError):
        load_csv(content)


def test_profile_does_not_mutate():
    data = pd.DataFrame({"x": [1, 2]})
    before = data.copy()
    profile(data)
    pd.testing.assert_frame_equal(data, before)
