from __future__ import annotations

import unittest

import pandas as pd

from data.preprocessing import add_time_features, build_preprocessor, clean_data, create_traffic_level


class TestPreprocessing(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "holiday": ["None", "Christmas Day", "None"],
                "temp": [280.0, 285.0, 290.0],
                "rain_1h": [0.0, 0.2, 1.0],
                "snow_1h": [0.0, 0.0, 0.0],
                "clouds_all": [20, 50, 90],
                "weather_main": ["Clear", "Clouds", "Rain"],
                "weather_description": ["sky", "broken clouds", "light rain"],
                "date_time": [
                    "2012-10-02 09:00:00",
                    "2012-10-06 10:00:00",
                    "2012-10-07 11:00:00",
                ],
                "traffic_volume": [1000, 4000, 7000],
            }
        )

    def test_time_features_added(self) -> None:
        out = add_time_features(self.df)
        self.assertIn("hour", out.columns)
        self.assertIn("weekday", out.columns)
        self.assertIn("is_weekend", out.columns)
        self.assertEqual(out.loc[1, "is_weekend"], 1)

    def test_traffic_level_created(self) -> None:
        out = create_traffic_level(self.df)
        self.assertIn("traffic_level", out.columns)
        self.assertEqual(set(out["traffic_level"].unique()), {"Low", "Medium", "High"})

    def test_clean_and_preprocessor(self) -> None:
        with_time = add_time_features(self.df)
        with_level = create_traffic_level(with_time)
        cleaned = clean_data(with_level)
        self.assertTrue((cleaned["holiday"] != "None").all())

        features = cleaned.drop(columns=["traffic_volume", "traffic_level", "date_time"])
        preprocessor = build_preprocessor(features)
        transformed = preprocessor.fit_transform(features)
        self.assertEqual(transformed.shape[0], len(features))


if __name__ == "__main__":
    unittest.main()
