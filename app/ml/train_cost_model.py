"""Train regression models to predict medical costs."""

import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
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

INDIAN_FEATURE_COLUMNS = [
    "age",
    "city_tier",
    "pre_existing_count",
    "has_cardiac",
    "has_diabetes",
    "has_renal",
    "past_claims_count",
    "family_size",
    "sum_insured_lakhs",
    "hospital_tier",
    "age_x_ped",
    "is_senior",
]
INDIAN_TARGET_COLUMN = "expected_5yr_hospital_bill_inr"
CITY_TIERS = ["Tier1", "Tier2", "Tier3"]
HOSPITAL_TIERS = ["mid_tier", "corporate_metro"]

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
    n_samples: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic Indian medical cost dataset for 5-year hospital bill prediction."""
    rng = np.random.default_rng(seed)

    age = rng.integers(21, 76, size=n_samples)
    city_tier = rng.choice(CITY_TIERS, size=n_samples, p=[0.40, 0.35, 0.25])

    has_diabetes = rng.binomial(1, np.where(age > 45, 0.38, 0.12)).astype(int)
    has_cardiac = rng.binomial(1, np.where(age > 50, 0.24, 0.05)).astype(int)
    has_renal = rng.binomial(1, np.where(age > 55, 0.14, 0.03)).astype(int)
    other_ped = rng.binomial(1, 0.20, size=n_samples)
    pre_existing_count = np.clip(
        has_diabetes + has_cardiac + has_renal + other_ped,
        0,
        4,
    )

    past_claims_count = np.clip(
        rng.poisson(lam=0.25 + 0.45 * pre_existing_count + np.where(age > 55, 0.4, 0.0)),
        0,
        4,
    )
    family_size = rng.integers(1, 6, size=n_samples)
    sum_insured_lakhs = rng.choice([3.0, 5.0, 10.0, 15.0, 25.0, 50.0], size=n_samples)

    corp_prob = np.select(
        [city_tier == "Tier1", city_tier == "Tier2", city_tier == "Tier3"],
        [0.72, 0.42, 0.20],
        default=0.40,
    )
    hospital_tier = np.where(
        rng.random(n_samples) < corp_prob,
        "corporate_metro",
        "mid_tier",
    )

    tier_multiplier = np.select(
        [city_tier == "Tier1", city_tier == "Tier2", city_tier == "Tier3"],
        [1.42, 1.12, 0.85],
        default=1.0,
    )
    hospital_multiplier = np.where(hospital_tier == "corporate_metro", 1.32, 1.0)
    sum_insured_factor = 1.0 + 0.008 * (sum_insured_lakhs - 5.0)

    base_bill = (
        35_000.0
        + age * 1_550.0
        + np.maximum(0, age - 45) * 2_100.0
        + (family_size - 1) * 18_000.0
        + pre_existing_count * 22_000.0
        + has_diabetes * 42_000.0
        + has_cardiac * 135_000.0
        + has_renal * 165_000.0
        + past_claims_count * 58_000.0
        + pre_existing_count * age * 420.0
    )

    # Realistic claim noise on top of strong clinical + utilization drivers.
    severity_multiplier = rng.lognormal(mean=0.0, sigma=0.14, size=n_samples)
    unobserved_shock = rng.normal(0.0, 26_000.0, size=n_samples)
    noisy_bill = (
        base_bill * tier_multiplier * hospital_multiplier * sum_insured_factor * severity_multiplier
        + unobserved_shock
    )
    expected_5yr_bill = np.round(np.clip(noisy_bill, 15_000.0, None), 2)

    age_x_ped = age * pre_existing_count
    is_senior = (age >= 60).astype(int)

    return pd.DataFrame(
        {
            "age": age.astype(int),
            "city_tier": city_tier,
            "pre_existing_count": pre_existing_count.astype(int),
            "has_cardiac": has_cardiac.astype(int),
            "has_diabetes": has_diabetes.astype(int),
            "has_renal": has_renal.astype(int),
            "past_claims_count": past_claims_count.astype(int),
            "family_size": family_size.astype(int),
            "sum_insured_lakhs": sum_insured_lakhs.astype(float),
            "hospital_tier": hospital_tier,
            "age_x_ped": age_x_ped.astype(int),
            "is_senior": is_senior,
            INDIAN_TARGET_COLUMN: expected_5yr_bill.astype(float),
        }
    )


def train_indian_cost_model(
    output_path: str | Path | None = INDIAN_MODEL_PATH,
    n_samples: int = 10_000,
    seed: int = 42,
    tune: bool = False,
    n_iter: int = 12,
    cv: int = 5,
) -> tuple[Pipeline, dict[str, float]]:
    """Train (and optionally 5-fold CV tune) the LightGBM Indian medical cost model."""
    df = generate_indian_medical_cost_dataset(n_samples=n_samples, seed=seed)
    x = df[INDIAN_FEATURE_COLUMNS]
    y = df[INDIAN_TARGET_COLUMN]

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=seed
    )

    # Winsorize extreme 99.5th-percentile catastrophic shocks on training targets only.
    upper_cap = float(np.quantile(y_train, 0.995))
    y_train_capped = y_train.clip(upper=upper_cap)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat_enc",
                OrdinalEncoder(categories=[CITY_TIERS, HOSPITAL_TIERS]),
                ["city_tier", "hospital_tier"],
            ),
        ],
        remainder="passthrough",
    )

    base_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                TransformedTargetRegressor(
                    regressor=_build_indian_regressor(seed=seed),
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ]
    )

    cv_r2: float | None = None
    if tune:
        param_distributions = {
            "regressor__regressor__n_estimators": [160, 240, 320, 420],
            "regressor__regressor__learning_rate": [0.03, 0.05, 0.06, 0.08],
            "regressor__regressor__num_leaves": [15, 23, 31, 45],
            "regressor__regressor__max_depth": [4, 5, 6, -1],
            "regressor__regressor__min_child_samples": [10, 20, 35, 50],
            "regressor__regressor__subsample": [0.75, 0.85, 1.0],
            "regressor__regressor__subsample_freq": [1],
            "regressor__regressor__colsample_bytree": [0.75, 0.85, 1.0],
        }
        search = RandomizedSearchCV(
            estimator=base_pipeline,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring="r2",
            random_state=seed,
            n_jobs=-1,
        )
        search.fit(x_train, y_train_capped)
        pipeline = search.best_estimator_
        cv_r2 = float(search.best_score_)
    else:
        pipeline = base_pipeline
        pipeline.fit(x_train, y_train_capped)

    preds = pipeline.predict(x_val)
    metrics = {
        "rmse": float(root_mean_squared_error(y_val, preds)),
        "r2": float(r2_score(y_val, preds)),
    }
    if cv_r2 is not None:
        metrics["cv_r2"] = cv_r2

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
    _, metrics = train_indian_cost_model(tune=True)
    cv_note = f", 5-fold CV R2: {metrics['cv_r2']:.4f}" if "cv_r2" in metrics else ""
    print(
        f"Trained LightGBM Indian cost model saved to {INDIAN_MODEL_PATH} "
        f"(RMSE: ₹{metrics['rmse']:,.2f}, R2: {metrics['r2']:.4f}{cv_note})"
    )
