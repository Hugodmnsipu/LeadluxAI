"""LightGBM quantile forecaster.

Trains three quantile regression models (q=0.10, 0.50, 0.90) on synthetic data
that mimics the distribution expected around ensemble_mean forecasts.

# TODO: replace synthetic training with real historical actuals after 30 days
        of data have been collected (compare forecasts.temperature_2m where
        lead_hours=0 against the t+0 analysis run).
"""

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

log = logging.getLogger(__name__)

FEATURE_COLS = [
    "ensemble_mean",
    "model_spread",
    "gfs_ecmwf_diff",
    "day_of_year_sin",
    "day_of_year_cos",
    "lead_bucket_encoded",
]

_QUANTILES = {
    "q10": 0.10,
    "q50": 0.50,
    "q90": 0.90,
}


def _lgb_params(alpha: float) -> dict:
    """Return LightGBM params for a given quantile."""
    return {
        "objective": "quantile",
        "alpha": alpha,
        "metric": "quantile",
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbose": -1,
    }


def _make_synthetic_dataset(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic training set normally distributed around ensemble_mean.

    Variance scales with model_spread to reflect real-world uncertainty.
    """
    rng = np.random.default_rng(seed)

    ensemble_mean = rng.normal(loc=15.0, scale=10.0, size=n)
    model_spread = rng.uniform(0.5, 5.0, size=n)
    gfs_ecmwf_diff = rng.normal(0, 1.5, size=n)
    day_of_year = rng.integers(1, 366, size=n)
    hour = rng.integers(0, 24, size=n)
    lead_bucket_encoded = rng.choice([0, 1, 2], size=n)

    # Residual noise grows with model_spread and lead bucket
    noise_scale = 0.5 + 0.3 * model_spread + 0.5 * lead_bucket_encoded
    target = ensemble_mean + rng.normal(0, noise_scale, size=n)

    return pd.DataFrame({
        "ensemble_mean": ensemble_mean,
        "model_spread": model_spread,
        "gfs_ecmwf_diff": gfs_ecmwf_diff,
        "day_of_year_sin": np.sin(2 * np.pi * day_of_year / 365),
        "day_of_year_cos": np.cos(2 * np.pi * day_of_year / 365),
        "lead_bucket_encoded": lead_bucket_encoded,
        "target": target,
    })


class QuantileForecaster:
    """Three-quantile LightGBM temperature forecaster."""

    def __init__(self) -> None:
        """Initialise models (untrained)."""
        self._models: dict[str, lgb.LGBMRegressor] = {}
        self._trained = False

    def train(self, df: pd.DataFrame | None = None) -> None:
        """Fit all three quantile models.

        If df is None, trains on synthetic data.
        df must contain FEATURE_COLS + 'target' column.
        """
        if df is None:
            log.info("Training on synthetic data (TODO: replace with actuals)")
            df = _make_synthetic_dataset()

        X = df[FEATURE_COLS].fillna(0)
        y = df["target"]

        for name, alpha in _QUANTILES.items():
            model = lgb.LGBMRegressor(**_lgb_params(alpha))
            model.fit(X, y)
            self._models[name] = model
            log.debug("Trained %s (alpha=%.2f)", name, alpha)

        self._trained = True
        log.info("QuantileForecaster trained on %d samples", len(df))

    def predict_prob_above(self, features_row: dict | pd.Series, threshold: float) -> float:
        """Estimate P(temperature > threshold) from the fitted quantile models.

        Fits a normal distribution using q10 and q90 as the 10th/90th percentile
        anchor points, centres it on q50, then returns 1 - CDF(threshold).
        Result is clipped to [0.02, 0.98].
        """
        if not self._trained:
            raise RuntimeError("Call train() before predict_prob_above()")

        row_df = pd.DataFrame([features_row])[FEATURE_COLS].fillna(0)

        q10 = float(self._models["q10"].predict(row_df)[0])
        q50 = float(self._models["q50"].predict(row_df)[0])
        q90 = float(self._models["q90"].predict(row_df)[0])

        # Recover sigma from q10/q90 span (covers ~2.56 std devs on each side)
        spread = q90 - q10
        sigma = max(spread / 2.563, 0.1)   # 0.1 °C floor to avoid zero sigma

        prob = 1.0 - norm.cdf(threshold, loc=q50, scale=sigma)
        return float(np.clip(prob, 0.02, 0.98))

    @property
    def is_trained(self) -> bool:
        """True if the forecaster has been fitted."""
        return self._trained
