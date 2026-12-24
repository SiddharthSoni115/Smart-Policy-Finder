"""Train regression models to predict medical costs."""

import argparse
import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    VotingRegressor,
)
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

_TIER1_CITIES = {
    "mumbai",
    "delhi",
    "new delhi",
    "ncr",
    "bengaluru",
    "bangalore",
    "hyderabad",
    "chennai",
    "kolkata",
    "pune",
    "ahmedabad",
    "gurgaon",
    "gurugram",
    "noida",
}
_TIER2_CITIES = {
    "jaipur",
    "lucknow",
    "chandigarh",
    "kochi",
    "indore",
    "surat",
    "nagpur",
    "coimbatore",
    "vadodara",
    "visakhapatnam",
    "bhopal",
    "patna",
    "bhubaneswar",
    "thiruvananthapuram",
    "mysuru",
    "mysore",
    "nashik",
    "rajkot",
    "madurai",
}


def _build_indian_regressor(seed: int, objective: str = "regression"):
    """Return LGBMRegressor when libomp is available, else HistGradientBoostingRegressor."""
    try:
        from lightgbm import LGBMRegressor

        params: dict[str, object] = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "num_leaves": 15,
            "random_state": seed,
            "verbose": -1,
        }
        if objective == "tweedie":
            params["objective"] = "tweedie"
            params["tweedie_variance_power"] = 1.4
        return LGBMRegressor(**params)
    except OSError:
        loss = "poisson" if objective == "tweedie" else "squared_error"
        return HistGradientBoostingRegressor(
            loss=loss,
            max_iter=200,
            learning_rate=0.05,
            max_depth=4,
            max_leaf_nodes=15,
            random_state=seed,
        )


def _build_ensemble_regressor(seed: int) -> VotingRegressor:
    """Build a multi-model boosting blend for skewed real-world healthcare costs."""
    try:
        from lightgbm import LGBMRegressor

        estimators = [
            (
                "lgbm_tweedie",
                LGBMRegressor(
                    objective="tweedie",
                    tweedie_variance_power=1.4,
                    n_estimators=260,
                    learning_rate=0.03,
                    max_depth=4,
                    num_leaves=15,
                    min_child_samples=35,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=0.85,
                    random_state=seed,
                    verbose=-1,
                ),
            ),
            (
                "lgbm_squared",
                LGBMRegressor(
                    objective="regression",
                    n_estimators=220,
                    learning_rate=0.03,
                    max_depth=4,
                    num_leaves=15,
                    min_child_samples=40,
                    subsample=0.85,
                    subsample_freq=1,
                    colsample_bytree=0.85,
                    random_state=seed,
                    verbose=-1,
                ),
            ),
            (
                "hgb_poisson",
                HistGradientBoostingRegressor(
                    loss="poisson",
                    max_iter=240,
                    learning_rate=0.03,
                    max_depth=4,
                    max_leaf_nodes=15,
                    min_samples_leaf=35,
                    random_state=seed,
                ),
            ),
        ]
        return VotingRegressor(estimators=estimators, weights=[0.45, 0.35, 0.20])
    except OSError:
        return VotingRegressor(
            estimators=[
                (
                    "hgb_poisson",
                    HistGradientBoostingRegressor(
                        loss="poisson",
                        max_iter=240,
                        learning_rate=0.03,
                        max_depth=4,
                        max_leaf_nodes=15,
                        min_samples_leaf=35,
                        random_state=seed,
                    ),
                ),
                (
                    "hgb_squared",
                    HistGradientBoostingRegressor(
                        loss="squared_error",
                        max_iter=220,
                        learning_rate=0.03,
                        max_depth=4,
                        max_leaf_nodes=15,
                        min_samples_leaf=40,
                        random_state=seed,
                    ),
                ),
            ],
            weights=[0.5, 0.5],
        )


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "cost_model.joblib"
INDIAN_MODEL_PATH = Path(__file__).resolve().parent / "cost_model.pkl"
MODEL_METADATA_PATH = Path(__file__).resolve().parent / "model_metadata.json"
DEFAULT_MEPS_CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "meps_h251_adults.csv"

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
EXTRA_MEPS_COLUMNS = [
    "sex",
    "has_arth",
    "has_emph",
    "has_chol",
    "total_chronic_all",
    "self_rated_health",
    "mental_health",
    "walking_limitation",
    "activity_limitation",
    "cognitive_limitation",
    "inscov",
    "povcat",
    "age_x_health",
]
MEPS_FEATURE_COLUMNS = [*INDIAN_FEATURE_COLUMNS, *EXTRA_MEPS_COLUMNS]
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


def _fit_indian_cost_pipeline(
    df: pd.DataFrame,
    output_path: str | Path | None = INDIAN_MODEL_PATH,
    seed: int = 42,
    tune: bool = False,
    n_iter: int = 12,
    cv: int = 5,
    n_jobs: int = -1,
    log_target: bool = True,
    objective: str = "regression",
    dataset_source: str = "synthetic_10k",
) -> tuple[Pipeline, dict[str, float]]:
    """Fit, validate, and optionally save the Indian medical cost pipeline."""
    feature_cols = (
        MEPS_FEATURE_COLUMNS
        if all(col in df.columns for col in MEPS_FEATURE_COLUMNS)
        else INDIAN_FEATURE_COLUMNS
    )
    x = df[feature_cols]
    y = df[INDIAN_TARGET_COLUMN]

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=seed
    )

    # Winsorize extreme upper-tail catastrophic shocks on training targets only.
    clip_q = 0.99 if not log_target else 0.995
    upper_cap = float(np.quantile(y_train, clip_q))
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

    if objective == "ensemble" and len(x_train) >= 200:
        base_regressor = _build_ensemble_regressor(seed=seed)
    else:
        base_regressor = _build_indian_regressor(
            seed=seed,
            objective="tweedie" if objective == "ensemble" else objective,
        )
        if len(x_train) < 200:
            adaptive_leaf = max(2, len(x_train) // 20)
            if isinstance(base_regressor, HistGradientBoostingRegressor):
                base_regressor.set_params(min_samples_leaf=adaptive_leaf)
            else:
                base_regressor.set_params(min_child_samples=adaptive_leaf)

    reg_step: object = (
        TransformedTargetRegressor(
            regressor=base_regressor,
            func=np.log1p,
            inverse_func=np.expm1,
        )
        if log_target
        else base_regressor
    )
    base_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", reg_step),
        ]
    )

    param_prefix = "regressor__regressor__" if log_target else "regressor__"
    cv_r2: float | None = None
    if tune and not isinstance(base_regressor, VotingRegressor):
        if isinstance(base_regressor, HistGradientBoostingRegressor):
            param_distributions = {
                f"{param_prefix}max_iter": [160, 220, 300],
                f"{param_prefix}learning_rate": [0.03, 0.05, 0.07],
                f"{param_prefix}max_leaf_nodes": [15, 23, 31],
                f"{param_prefix}max_depth": [3, 4, 5],
                f"{param_prefix}min_samples_leaf": [20, 35, 50],
            }
        else:
            param_distributions = {
                f"{param_prefix}n_estimators": [160, 220, 300],
                f"{param_prefix}learning_rate": [0.03, 0.05, 0.07],
                f"{param_prefix}num_leaves": [15, 23, 31],
                f"{param_prefix}max_depth": [3, 4, 5],
                f"{param_prefix}min_child_samples": [20, 35, 50],
                f"{param_prefix}subsample": [0.8, 0.9, 1.0],
                f"{param_prefix}subsample_freq": [1],
                f"{param_prefix}colsample_bytree": [0.8, 0.9, 1.0],
            }
        search = RandomizedSearchCV(
            estimator=base_pipeline,
            param_distributions=param_distributions,
            n_iter=n_iter,
            cv=cv,
            scoring="r2",
            random_state=seed,
            n_jobs=n_jobs,
        )
        search.fit(x_train, y_train_capped)
        pipeline = search.best_estimator_
        cv_r2 = float(search.best_score_)
    else:
        if tune and isinstance(base_regressor, VotingRegressor):
            from sklearn.model_selection import cross_val_score

            cv_scores = cross_val_score(
                base_pipeline, x_train, y_train_capped, cv=cv, scoring="r2", n_jobs=n_jobs
            )
            cv_r2 = float(np.mean(cv_scores))
        pipeline = base_pipeline
        pipeline.fit(x_train, y_train_capped)

    preds = np.maximum(0.0, pipeline.predict(x_val))
    decile_bins = pd.qcut(preds, q=min(10, len(preds)), labels=False, duplicates="drop")
    decile_df = pd.DataFrame({"y": y_val.to_numpy(), "p": preds, "decile": decile_bins})
    decile_means = decile_df.groupby("decile")[["y", "p"]].mean()
    actuarial_decile_r2 = (
        float(r2_score(decile_means["y"], decile_means["p"]))
        if len(decile_means) >= 2
        else 0.0
    )

    metrics: dict[str, float] = {
        "rmse": float(root_mean_squared_error(y_val, preds)),
        "mae": float(mean_absolute_error(y_val, preds)),
        "r2": float(r2_score(y_val, preds)),
        "capped_10l_r2": float(
            r2_score(np.clip(y_val, None, 1_000_000.0), np.clip(preds, None, 1_000_000.0))
        ),
        "log_r2": float(r2_score(np.log1p(y_val), np.log1p(preds))),
        "actuarial_decile_r2": actuarial_decile_r2,
    }
    if cv_r2 is not None:
        metrics["cv_r2"] = cv_r2

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(pipeline, fh)
        meta_path = path.parent / "model_metadata.json"
        meta_path.write_text(
            json.dumps(
                {
                    "dataset_source": dataset_source,
                    "n_rows": len(df),
                    "n_features": len(feature_cols),
                    "n_train": len(x_train),
                    "n_val": len(x_val),
                    "regressor": type(base_regressor).__name__,
                    "objective": objective,
                    "log_target": log_target,
                    "metrics": {k: round(v, 4) for k, v in metrics.items()},
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return pipeline, metrics


def _normalize_city_tier_series(series: pd.Series) -> pd.Series:
    """Map city names or US/Indian region strings into Tier1, Tier2, or Tier3."""
    region_map = {
        "northeast": "Tier1",
        "southeast": "Tier2",
        "southwest": "Tier2",
        "northwest": "Tier3",
    }

    def _map_one(raw: object) -> str:
        val = str(raw or "").strip().lower()
        if val in {"tier1", "tier 1", "t1"} or val in _TIER1_CITIES:
            return "Tier1"
        if val in {"tier2", "tier 2", "t2"} or val in _TIER2_CITIES:
            return "Tier2"
        if val in region_map:
            return region_map[val]
        return "Tier3"

    return series.map(_map_one)


def load_real_medical_cost_csv(
    csv_path: str | Path,
    target_col: str | None = None,
    usd_to_inr: float = 85.0,
    years_multiplier: float = 5.0,
) -> pd.DataFrame:
    """Load a real medical cost CSV (Indian claims or Kaggle insurance.csv) into model schema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Real dataset CSV not found: {path}")

    raw = pd.read_csv(path)
    if len(raw) < 25:
        raise ValueError(f"Dataset must have at least 25 rows to train/validate (got {len(raw)}).")

    cols = {c.lower().strip(): c for c in raw.columns}
    is_kaggle_schema = "charges" in cols and "age" in cols and INDIAN_TARGET_COLUMN not in cols

    age_col = cols.get("age")
    if age_col is None:
        raise ValueError("Real CSV must include an 'age' column.")
    age = pd.to_numeric(raw[age_col], errors="coerce").fillna(40).clip(1, 100).astype(int)

    if "city_tier" in cols:
        city_tier = _normalize_city_tier_series(raw[cols["city_tier"]])
    elif "city" in cols:
        city_tier = _normalize_city_tier_series(raw[cols["city"]])
    elif "region" in cols:
        city_tier = _normalize_city_tier_series(raw[cols["region"]])
    else:
        city_tier = pd.Series(["Tier2"] * len(raw), index=raw.index)

    if is_kaggle_schema:
        smoker_raw = raw[cols["smoker"]].astype(str).str.lower().str.strip() if "smoker" in cols else pd.Series(["no"] * len(raw))
        bmi = pd.to_numeric(raw[cols["bmi"]], errors="coerce").fillna(25.0) if "bmi" in cols else pd.Series([25.0] * len(raw))
        children = pd.to_numeric(raw[cols["children"]], errors="coerce").fillna(0).clip(0, 8) if "children" in cols else pd.Series([0] * len(raw))

        has_cardiac = smoker_raw.isin({"yes", "1", "true"}).astype(int)
        has_diabetes = (bmi >= 30.0).astype(int)
        has_renal = pd.Series([0] * len(raw), index=raw.index, dtype=int)
        pre_existing_count = (has_cardiac + has_diabetes).clip(0, 4).astype(int)
        family_size = (children + 1).clip(1, 8).astype(int)
        past_claims_count = has_cardiac.astype(int)
        sum_insured_lakhs = pd.Series([10.0] * len(raw), index=raw.index, dtype=float)
        hospital_tier = np.where(city_tier == "Tier1", "corporate_metro", "mid_tier")
        target_series = (
            pd.to_numeric(raw[cols["charges"]], errors="coerce") * float(usd_to_inr) * float(years_multiplier)
        )
    else:
        if target_col and target_col in raw.columns:
            resolved_target = target_col
        else:
            candidates = [
                INDIAN_TARGET_COLUMN,
                "5yr_bill_inr",
                "hospital_bill_inr",
                "claim_amount_inr",
                "annual_bill_inr",
                "charges",
            ]
            resolved_target = next((cols[c] for c in candidates if c in cols), "")
            if not resolved_target:
                raise ValueError(
                    f"Could not find target cost column. Pass --target-col explicitly. Found: {list(raw.columns)}"
                )

        if "pre_existing_conditions" in cols:
            ped_text = raw[cols["pre_existing_conditions"]].fillna("").astype(str).str.lower()
            has_cardiac = ped_text.str.contains("cardiac|heart|coronary|cad").astype(int)
            has_diabetes = ped_text.str.contains("diabet").astype(int)
            has_renal = ped_text.str.contains("renal|kidney|ckd").astype(int)
            pre_existing_count = ped_text.apply(
                lambda s: len([p for p in s.split(",") if p.strip() and p.strip() != "none"])
            ).clip(0, 4).astype(int)
        else:
            has_cardiac = pd.to_numeric(raw[cols["has_cardiac"]], errors="coerce").fillna(0).astype(int) if "has_cardiac" in cols else pd.Series([0] * len(raw), index=raw.index)
            has_diabetes = pd.to_numeric(raw[cols["has_diabetes"]], errors="coerce").fillna(0).astype(int) if "has_diabetes" in cols else pd.Series([0] * len(raw), index=raw.index)
            has_renal = pd.to_numeric(raw[cols["has_renal"]], errors="coerce").fillna(0).astype(int) if "has_renal" in cols else pd.Series([0] * len(raw), index=raw.index)
            if "pre_existing_count" in cols:
                pre_existing_count = pd.to_numeric(raw[cols["pre_existing_count"]], errors="coerce").fillna(0).clip(0, 4).astype(int)
            else:
                pre_existing_count = (has_cardiac + has_diabetes + has_renal).clip(0, 4).astype(int)

        past_claims_count = pd.to_numeric(raw[cols["past_claims_count"]], errors="coerce").fillna(0).clip(0, 4).astype(int) if "past_claims_count" in cols else pd.Series([0] * len(raw), index=raw.index)
        family_size = pd.to_numeric(raw[cols["family_size"]], errors="coerce").fillna(1).clip(1, 10).astype(int) if "family_size" in cols else pd.Series([1] * len(raw), index=raw.index)
        sum_insured_lakhs = pd.to_numeric(raw[cols["sum_insured_lakhs"]], errors="coerce").fillna(10.0).clip(1.0, 200.0).astype(float) if "sum_insured_lakhs" in cols else pd.Series([10.0] * len(raw), index=raw.index)
        if "hospital_tier" in cols:
            hospital_tier = np.where(
                raw[cols["hospital_tier"]].astype(str).str.lower().str.contains("corp|metro"),
                "corporate_metro",
                "mid_tier",
            )
        else:
            hospital_tier = np.where(city_tier == "Tier1", "corporate_metro", "mid_tier")

        scale = 1.0 if resolved_target == INDIAN_TARGET_COLUMN else float(years_multiplier)
        target_series = pd.to_numeric(raw[resolved_target], errors="coerce") * scale

    valid_mask = target_series.notna() & (target_series > 0)
    out_dict: dict[str, object] = {
        "age": age,
        "city_tier": city_tier,
        "pre_existing_count": pre_existing_count,
        "has_cardiac": has_cardiac,
        "has_diabetes": has_diabetes,
        "has_renal": has_renal,
        "past_claims_count": past_claims_count,
        "family_size": family_size,
        "sum_insured_lakhs": sum_insured_lakhs,
        "hospital_tier": hospital_tier,
        "age_x_ped": age * pre_existing_count,
        "is_senior": (age >= 60).astype(int),
    }
    if not is_kaggle_schema and all(extra in cols for extra in EXTRA_MEPS_COLUMNS):
        for extra in EXTRA_MEPS_COLUMNS:
            out_dict[extra] = pd.to_numeric(raw[cols[extra]], errors="coerce").fillna(0).astype(int)
    out_dict[INDIAN_TARGET_COLUMN] = target_series.round(2)
    out = pd.DataFrame(out_dict)
    return out.loc[valid_mask].reset_index(drop=True)


def train_indian_cost_model(
    output_path: str | Path | None = INDIAN_MODEL_PATH,
    n_samples: int = 10_000,
    seed: int = 42,
    tune: bool = False,
    n_iter: int = 12,
    cv: int = 5,
) -> tuple[Pipeline, dict[str, float]]:
    """Train (and optionally 5-fold CV tune) the Indian medical cost model on synthetic data."""
    df = generate_indian_medical_cost_dataset(n_samples=n_samples, seed=seed)
    return _fit_indian_cost_pipeline(
        df=df,
        output_path=output_path,
        seed=seed,
        tune=tune,
        n_iter=n_iter,
        cv=cv,
    )


def train_indian_cost_model_from_csv(
    csv_path: str | Path,
    output_path: str | Path | None = INDIAN_MODEL_PATH,
    seed: int = 42,
    tune: bool = True,
    n_iter: int = 12,
    cv: int = 5,
    target_col: str | None = None,
    usd_to_inr: float = 85.0,
    years_multiplier: float = 5.0,
    n_jobs: int = 1,
) -> tuple[Pipeline, dict[str, float]]:
    """Train the 5-year Indian medical cost model from a real-world CSV dataset."""
    df = load_real_medical_cost_csv(
        csv_path=csv_path,
        target_col=target_col,
        usd_to_inr=usd_to_inr,
        years_multiplier=years_multiplier,
    )
    pipeline, metrics = _fit_indian_cost_pipeline(
        df=df,
        output_path=output_path,
        seed=seed,
        tune=tune,
        n_iter=n_iter,
        cv=cv,
        n_jobs=n_jobs,
        log_target=False,
        objective="ensemble",
        dataset_source=f"real_csv:{Path(csv_path).name}",
    )
    metrics["rows"] = float(len(df))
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


def main() -> None:
    """CLI entry point to train the Indian medical cost model (real CSV or synthetic)."""
    parser = argparse.ArgumentParser(description="Train Smart Policy Finder 5-year cost model.")
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to a real medical cost CSV (Indian claims or Kaggle insurance.csv).",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default=None,
        help="Optional explicit target cost column name in the CSV.",
    )
    parser.add_argument(
        "--usd-to-inr",
        type=float,
        default=85.0,
        help="FX multiplier when adapting USD medical cost CSVs (default: 85.0).",
    )
    parser.add_argument(
        "--years-multiplier",
        type=float,
        default=5.0,
        help="Multiplier to convert annual claim figures to 5-year bills (default: 5.0).",
    )
    parser.add_argument("--no-tune", action="store_true", help="Skip 5-fold CV hyperparameter search.")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic 10k training data.")
    args = parser.parse_args()

    resolved_csv = Path(args.data_path) if args.data_path else (
        DEFAULT_MEPS_CSV_PATH if (not args.synthetic and DEFAULT_MEPS_CSV_PATH.exists()) else None
    )

    if resolved_csv is not None:
        _, metrics = train_indian_cost_model_from_csv(
            csv_path=resolved_csv,
            tune=not args.no_tune,
            target_col=args.target_col,
            usd_to_inr=args.usd_to_inr,
            years_multiplier=args.years_multiplier,
        )
        source_label = f"real CSV ({resolved_csv.name}, {int(metrics['rows'])} rows)"
    else:
        _, metrics = train_indian_cost_model(tune=not args.no_tune)
        source_label = "synthetic 10k Indian dataset"

    cv_note = f", 5-fold CV R2: {metrics['cv_r2']:.4f}" if "cv_r2" in metrics else ""
    print(
        f"Trained cost model from {source_label} -> {INDIAN_MODEL_PATH} "
        f"(RMSE: ₹{metrics['rmse']:,.2f}, MAE: ₹{metrics['mae']:,.2f}, "
        f"R2: {metrics['r2']:.4f}, Decile Calibration R2: {metrics['actuarial_decile_r2']:.4f}{cv_note})"
    )


if __name__ == "__main__":
    main()
