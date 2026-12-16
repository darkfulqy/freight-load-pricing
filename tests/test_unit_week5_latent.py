"""Unit tests for the Week 5 latent rate model."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import TARGET
from src.latent_rate import LatentRateModel


def synthetic(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    h, m = rng.uniform(1, 168, n), rng.uniform(50, 2850, n)
    im = rng.random(n) < 0.2
    z = 1.9 - 2.0 * h / 100 - 0.75 * m / 1000 + rng.normal(size=n) * np.where(im, 1.5, 1.0)
    df = pd.DataFrame({
        "hours_to_pickup": h, "lane_distance_miles": m,
        "equipment_type": np.where(im, "Intermodal", "Reefer"), TARGET: 1 + 9 / (1 + np.exp(-z)),
    })
    df.loc[rng.random(n) < 0.08, "hours_to_pickup"] = np.nan
    df.loc[rng.random(n) < 0.07, "lane_distance_miles"] = np.nan
    return df


class TestLatentRateModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = synthetic()
        cls.model = LatentRateModel().fit(cls.df)

    def test_recovers_known_coefficients(self) -> None:
        np.testing.assert_allclose(self.model.coef_, [1.9, -2.0, -0.75], atol=0.12)
        np.testing.assert_allclose(self.model.sigma_, [1.0, 1.5], atol=0.12)

    def test_intervals_cover_fresh_data(self) -> None:
        new = synthetic(seed=1)
        lo, hi = self.model.predict_interval(new, 0.90)
        y = new[TARGET].to_numpy()
        self.assertAlmostEqual(float(np.mean((y >= lo) & (y <= hi))), 0.90, delta=0.02)

    def test_mean_matches_integrated_quantiles(self) -> None:
        d = self.df.head(50)
        q = np.stack([self.model.quantile(d, (i + 0.5) / 100) for i in range(100)])
        np.testing.assert_allclose(q.mean(axis=0), self.model.predict(d), atol=0.01)

    def test_extreme_and_missing_inputs_stay_in_band(self) -> None:
        d = pd.DataFrame({
            "hours_to_pickup": [72.0, np.nan, 1000.0, -10.0, np.nan],
            "lane_distance_miles": [1400.0, 1400.0, 6000.0, 10.0, np.nan], "equipment_type": "Reefer"})
        lo, hi = self.model.predict_interval(d, 0.90)
        p = self.model.predict(d)
        self.assertTrue(np.all((self.model.lo_ < lo) & (lo < p) & (p < hi) & (hi < self.model.hi_)))
        self.assertGreater(hi[1] - lo[1], hi[0] - lo[0])  # unknown lead time widens the interval

    def test_prediction_ignores_target_and_post_outcome_columns(self) -> None:
        d = self.df.head(20).assign(finance_settlement_code="x", carrier_bids_received=99)
        np.testing.assert_array_equal(self.model.predict(d.drop(columns=TARGET)), self.model.predict(self.df.head(20)))

    def test_json_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            back = LatentRateModel.load(self.model.save(Path(tmp) / "m.json"))
        np.testing.assert_array_equal(back.predict(self.df), self.model.predict(self.df))


if __name__ == "__main__":
    unittest.main()
