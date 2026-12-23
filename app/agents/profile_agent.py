"""Profile agent: validates, normalizes, and enriches user insurance profiles."""

from typing import Any

from app.api.schemas import UserProfile
from app.ml.predictor import map_city_to_tier

_RISK_ALIASES: dict[str, str] = {
    "low": "low",
    "conservative": "low",
    "cautious": "low",
    "risk-averse": "low",
    "medium": "medium",
    "moderate": "medium",
    "balanced": "medium",
    "high": "high",
    "aggressive": "high",
    "tolerant": "high",
}


def _dedupe_clean(items: list[str], lowercase: bool = True) -> list[str]:
    """Strip, deduplicate, and optionally lowercase a list of strings preserving order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in items:
        value = " ".join(str(raw).split())
        if not value:
            continue
        normalized = value.lower() if lowercase else value
        key = normalized.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(normalized)
    return cleaned


def _coerce_string_list(value: Any) -> list[str]:
    """Accept a list/tuple/set of strings or a comma-separated string."""
    if value is None:
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    raise ValueError(f"Expected a list or comma-separated string, got {type(value).__name__}")


class ProfileAgent:
    """Extracts and normalizes shopper constraints and coverage priorities."""

    def normalize(self, raw_profile: UserProfile | dict[str, Any]) -> UserProfile:
        """Validate raw user input and normalize it into a `UserProfile`."""
        if isinstance(raw_profile, dict):
            payload = dict(raw_profile)
            if "pre_existing_conditions" in payload:
                payload["pre_existing_conditions"] = _coerce_string_list(
                    payload["pre_existing_conditions"]
                )
            if "chronic_conditions" in payload:
                payload["chronic_conditions"] = _coerce_string_list(payload["chronic_conditions"])
            profile = UserProfile.model_validate(payload)
        elif isinstance(raw_profile, UserProfile):
            profile = raw_profile
        else:
            raise TypeError(f"Unsupported profile input type: {type(raw_profile).__name__}")

        if profile.age < 0 or profile.age > 120:
            raise ValueError(f"Age must be between 0 and 120, got {profile.age}")

        city_clean = " ".join(profile.city.split()).title() if profile.city.strip() else ""
        city_tier = map_city_to_tier(city_clean) if city_clean else (profile.city_tier or "Tier3")

        raw_peds = profile.pre_existing_conditions or profile.chronic_conditions
        pre_existing = _dedupe_clean(raw_peds, lowercase=True)
        conditions = _dedupe_clean(
            profile.chronic_conditions or pre_existing,
            lowercase=True,
        )

        risk = _RISK_ALIASES.get(profile.risk_tolerance.strip().lower(), "medium")
        providers = _dedupe_clean(profile.preferred_providers, lowercase=False)
        priorities = _dedupe_clean(profile.coverage_priorities, lowercase=True)

        if conditions:
            for inferred in ("chronic care", "prescription drugs", "chronic_care_coverage"):
                if inferred not in priorities:
                    priorities.append(inferred)

        if profile.expected_doctor_visits >= 6 and "low_deductible" not in priorities:
            priorities.append("low_deductible")

        effective_family_size = max(1, int(profile.family_size), int(profile.household_size))
        if effective_family_size >= 3:
            for inferred in ("pediatric", "family_coverage"):
                if inferred not in priorities:
                    priorities.append(inferred)

        if providers and "broad_network" not in priorities:
            priorities.append("broad_network")

        if risk == "low" and "low out-of-pocket max" not in priorities:
            priorities.append("low out-of-pocket max")

        return UserProfile(
            age=int(profile.age),
            city=city_clean,
            city_tier=city_tier,
            family_size=max(1, int(profile.family_size)),
            pre_existing_conditions=pre_existing,
            annual_budget=max(0.0, round(float(profile.annual_budget), 2)),
            household_size=max(1, int(profile.household_size)),
            monthly_budget=max(0.0, round(float(profile.monthly_budget), 2)),
            expected_doctor_visits=max(0, int(profile.expected_doctor_visits)),
            chronic_conditions=conditions,
            preferred_providers=providers,
            risk_tolerance=risk,
            coverage_priorities=priorities,
        )

    def analyze(self, raw_profile: UserProfile | dict[str, Any]) -> UserProfile:
        """Alias for `normalize` to validate, normalize, and enrich a shopper profile."""
        return self.normalize(raw_profile)

    def build_search_query(self, profile: UserProfile, user_query: str = "") -> str:
        """Build a descriptive RAG query combining explicit user text and profile traits."""
        terms: list[str] = []
        if user_query.strip():
            terms.append(user_query.strip())
        terms.extend(profile.coverage_priorities)
        terms.extend(profile.chronic_conditions)
        terms.extend(profile.preferred_providers)

        if profile.expected_doctor_visits >= 6:
            terms.append("specialist primary care copay")
        if profile.risk_tolerance == "low":
            terms.append("low deductible out-of-pocket maximum")
        elif profile.risk_tolerance == "high":
            terms.append("preventive care HSA high deductible")

        if not terms:
            terms.append("preventive care primary care prescription drugs deductible")

        return " ".join(terms)
