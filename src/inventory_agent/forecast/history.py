"""Past daily sales in the one shape the forecast code uses.

A history is a table with one row per day and one column per product. A day before a product's
first sale is empty, not zero, so the model never learns that a new product sold nothing.
"""

import pandas as pd
from sqlalchemy import Engine, text


def to_history(rows: pd.DataFrame) -> pd.DataFrame:
    """Add up rows with a date, sku and units_sold. Negative units count as no sales."""
    units = rows["units_sold"].astype(float).clip(lower=0)
    history = (
        rows.assign(date=pd.to_datetime(rows["date"]), units_sold=units)
        .pivot_table(index="date", columns="sku", values="units_sold", aggfunc="sum")
        .asfreq("D")
    )
    history.columns.name = "sku"
    return history


def to_categories(rows: pd.DataFrame) -> pd.Series:
    """Each sku's category. If it changed, the latest day wins."""
    return rows.sort_values("date").groupby("sku")["category"].last()


def read_history(engine: Engine) -> tuple[pd.DataFrame, pd.Series]:
    """The sales history, and each sku's category."""
    # Negative units are corrected per source row, so this needs v_sales, not v_product_daily.
    query = text(
        "SELECT date, sku, category, SUM(GREATEST(units_sold, 0)) AS units_sold FROM v_sales "
        "GROUP BY date, sku, category"
    )
    with engine.connect() as connection:
        rows = pd.read_sql(query, connection)
    if rows.empty:
        raise ValueError("There are no sales in the database. Run `inventory-agent load` first.")
    return to_history(rows), to_categories(rows)
