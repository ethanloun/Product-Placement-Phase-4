from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.data import engineer_features, load_retail_data, prepare_data


def make_synthetic_csv(path: Path) -> None:
    rows = []
    rng = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=70, freq="D")
    for store in ["S001", "S002"]:
        for product in ["P0001", "P0002"]:
            for date in dates:
                demand = int(rng.integers(20, 200))
                rows.append(
                    {
                        "Date": date,
                        "Store_ID": store,
                        "Product_ID": product,
                        "Category": "Electronics",
                        "Region": "North",
                        "Inventory_Level": 200,
                        "Units_Sold": demand,
                        "Units_Ordered": 100,
                        "Price": 50,
                        "Discount": 5,
                        "Weather": "Sunny",
                        "Promotion": "No",
                        "Competitor_Pricing": 52,
                        "Seasonality": "Winter",
                        "Epidemic": "No",
                        "Demand": demand,
                    }
                )
    pd.DataFrame(rows).to_csv(path, index=False)


class PipelineTest(unittest.TestCase):
    def test_prepare_data_uses_chronological_partitions(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "retail.csv"
            make_synthetic_csv(source)
            prepared = prepare_data(source, window=14)
        self.assertLess(prepared.train["date"].max(), prepared.validation["date"].min())
        self.assertLess(prepared.validation["date"].max(), prepared.test["date"].min())
        self.assertTrue(
            set(prepared.feature_columns).isdisjoint({"demand", "units_sold", "revenue", "demand_forecast"})
        )
        self.assertTrue(prepared.train["demand_class"].isin([0, 1, 2]).all())
