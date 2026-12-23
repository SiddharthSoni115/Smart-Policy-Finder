"""Train regression models to predict medical costs."""

import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


def _build_indian_regressor(seed: int):
    """Return LGBMRegressor when libomp is available, else HistGradientBoostingRegressor."""
    try:
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            n_estimators=160,
            learning_rate=0.06,
            max_depth=4,
            num_leaves=15,
            random_state=seed,
            verbose=-1,
        )
    except OSError:
        return HistGradientBoostingRegressor(
            max_iter=160,
            learning_rate=0.06,
            max_depth=4,
            max_leaf_nodes=15,
            random_state=seed,
        )

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "cost_model.joblib"
INDIAN_MODEL_PATH = Path(__file__).resolve().parent / "cost_model.pkl"

INDIAN_FEATURE_COLUMNS = ["age", "city_tier", "pre_existing_count"]
INDIAN_TARGET_COLUMN = "expected_5yr_hospital_bill_inr"
CITY_TIERS = ["Tier1", "Tier2", "Tier3"]

FEATURE_NAMES = [
    "age",
    "household_size",
    "expected_doctor_visits",
    "chronic_condition_count",
    "deductible",
    "out_of_pocket_max",
    "coinsurance_rate",
    "copay_primary",
]


def generate_indian_medical_cost_dataset(
    n_samples: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic Indian medical cost dataset for 5-year hospital bill prediction."""
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 76, size=n_samples)
    city_tier = rng.choice(CITY_TIERS, size=n_samples, p=[0.40, 0.35, 0.25])
    # Older individuals tend to have slightly more pre-existing conditions.
    base_ped = rng.poisson(lam=np.where(age > 45, 1.4, 0.5))
    pre_existing_count = np.clip(base_ped, 0, 4)

    tier_multiplier = np.select(
        [city_tier == "Tier1", city_tier == "Tier2", city_tier == "Tier3"],
        [1.45, 1.12, 0.85],
        default=1.0,
    )

    base_bill = (
        45_000.0
        + age * 1_850.0
        + np.maximum(0, age - 45) * 2_600.0
        + pre_existing_count * 62_000.0
        + pre_existing_count * age * 620.0
    )
    noisy_bill = base_bill * tier_multiplier + rng.normal(0.0, 14_000.0, size=n_samples)
    expected_5yr_bill = np.round(np.clip(noisy_bill, 15_000.0, None), 2)

    return pd.DataFrame(
        {
            "age": age.astype(int),
            "city_tier": city_tier,
            "pre_existing_count": pre_existing_count.astype(int),
            INDIAN_TARGET_COLUMN: expected_5yr_bill.astype(float),
        }
    )


def train_indian_cost_model(
    output_path: str | Path | None = INDIAN_MODEL_PATH,
    n_samples: int = 1000,
    seed: int = 42,
) -> tuple[Pipeline, dict[str, float]]:
    """Train a LightGBM Regressor on the synthetic Indian medical cost dataset."""
    df = generate_indian_medical_cost_dataset(n_samples=n_samples, seed=seed)
    x = df[INDIAN_FEATURE_COLUMNS]
    y = df[INDIAN_TARGET_COLUMN]

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=seed
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "city_tier_enc",
                OrdinalEncoder(categories=[CITY_TIERS]),
                ["city_tier"],
            ),
        ],
        remainder="passthrough",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", _build_indian_regressor(seed=seed)),
        ]
    )
    pipeline.fit(x_train, y_train)

    preds = pipeline.predict(x_val)
    metrics = {
        "rmse": float(root_mean_squared_error(y_val, preds)),
        "r2": float(r2_score(y_val, preds)),
    }

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(pipeline, fh)

    return pipeline, metrics


def generate_synthetic_training_data(
    n_samples: int = 1500,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic synthetic policyholder + plan cost training records."""
    rng = np.random.default_rng(seed)

    age = rng.integers(20, 75, size=n_samples)
    household_size = rng.integers(1, 6, size=n_samples)
    visits = rng.integers(0, 18, size=n_samples)
    chronic_count = rng.integers(0, 4, size=n_samples)
    deductible = rng.choice([500, 1000, 1500, 3000, 5000, 7000], size=n_samples)
    oop_max = deductible + rng.choice([1500, 2500, 3500, 4500], size=n_samples)
    coinsurance = rng.choice([0.1, 0.2, 0.3, 0.4], size=n_samples)
    copay = rng.choice([15, 25, 35, 50], size=n_samples)

    # Underlying expected gross medical utilization before insurance cost-sharing
    gross_utilization = (
        400.0
        + age * 28.0
        + (household_size - 1) * 450.0
        + visits * 240.0
        + chronic_count * 1850.0
        + rng.normal(0.0, 350.0, size=n_samples)
    )
    gross_utilization = np.clip(gross_utilization, 0.0, None)

    copay_total = visits * copay
    remaining_after_copay = np.clip(gross_utilization - copay_total, 0.0, None)
    deductible_paid = np.minimum(remaining_after_copay, deductible)
    coinsurance_base = np.clip(remaining_after_copay - deductible_paid, 0.0, None)
    oop_cost = copay_total + deductible_paid + coinsurance_base * coinsurance
    oop_cost = np.minimum(oop_cost, oop_max)

    features = np.column_stack(
        [
            age,
            household_size,
            visits,
            chronic_count,
            deductible,
            oop_max,
            coinsurance,
            copay,
        ]
    ).astype(float)
    return features, oop_cost.astype(float)


def train_model(
    output_path: str | Path | None = DEFAULT_MODEL_PATH,
    n_samples: int = 1500,
    seed: int = 42,
) -> tuple[GradientBoostingRegressor, float]:
    """Train the out-of-pocket cost predictor and optionally save it to disk."""
    features, target = generate_synthetic_training_data(n_samples=n_samples, seed=seed)
    split = int(0.8 * len(features))
    x_train, x_val = features[:split], features[split:]
    y_train, y_val = target[:split], target[split:]

    model = GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.06,
        max_depth=3,
        random_state=seed,
    )
    model.fit(x_train, y_train)
    val_mae = float(mean_absolute_error(y_val, model.predict(x_val)))

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)

    return model, val_mae


if __name__ == "__main__":
    _, metrics = train_indian_cost_model()
    print(
        f"Trained LightGBM Indian cost model saved to {INDIAN_MODEL_PATH} "
        f"(RMSE: ₹{metrics['rmse']:,.2f}, R2: {metrics['r2']:.4f})"
    )
