from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor


class XGBoostForecaster:
    def __init__(self, n_estimators: int = 400, max_depth: int = 4,
                 learning_rate: float = 0.05):
        self.model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBoostForecaster":
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)