"""CSV loading and descriptive profiling for exploratory research."""
from io import BytesIO

import pandas as pd

MAX_BYTES = 10 * 1024 * 1024


def load_csv(content: bytes) -> pd.DataFrame:
    """Read a UTF-8 CSV within the local upload limit."""
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Provide a nonempty CSV of at most 10 MiB.")
    try:
        frame = pd.read_csv(BytesIO(content), encoding="utf-8-sig")
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Could not read CSV. Check its encoding and format.") from exc
    if frame.empty:
        raise ValueError("CSV must contain a header and at least one data row.")
    return frame


def profile(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize types and missing values without modifying the input."""
    return pd.DataFrame({
        "column": frame.columns,
        "type": [str(dtype) for dtype in frame.dtypes],
        "missing": frame.isna().sum().to_numpy(),
        "missing_fraction": frame.isna().mean().to_numpy(),
        "unique": frame.nunique().to_numpy(),
    })
