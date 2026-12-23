"""Advisor agent: synthesizes quantitative cost estimates and RAG comparisons into ranked advice."""

from app.api.schemas import (
    CostPrediction,
    PlainEnglishRecommendation,
    PlanRecommendation,
    PolicyComparisonItem,
    PolicyCostRanking,
    PolicyTrapReport,
    TrapComparisonRow,
    UserProfile,
)

_RISK_WEIGHTS: dict[str, dict[str, float]] = {
    "low": {"risk": 0.35, "coverage": 0.30, "value": 0.20, "budget": 0.15},
    "medium": {"value": 0.30, "coverage": 0.30, "budget": 0.20, "risk": 0.20},
    "high": {"budget": 0.35, "value": 0.35, "coverage": 0.20, "risk": 0.10},
}


class AdvisorAgent:
    """Ranks health plans and produces clear trade-offs and personalized rationale."""

    def _compute_coverage_score(self, comparison: PolicyComparisonItem) -> float:
        """Score plan coverage fit in [0, 1] from highlights, gaps, and RAG relevance."""
        highlight_count = len(comparison.coverage_highlights)
        gap_count = len(comparison.gaps)
        clause_score = (
            max((c.score for c in comparison.matched_clauses), default=0.0) * 0.25
        )
        raw = 0.45 + 0.11 * highlight_count - 0.13 * gap_count + clause_score
        return max(0.0, min(1.0, raw))

    def _compute_risk_score(
        self,
        comparison: PolicyComparisonItem,
        prediction: CostPrediction,
    ) -> float:
        """Score protection against high out-of-pocket medical bills in [0, 1]."""
        oop_ratio = comparison.out_of_pocket_max / 10000.0
        deductible_ratio = comparison.deductible / 8000.0
        worst_case_penalty = max(0.0, (prediction.worst_case_annual_cost - 10000.0) / 15000.0)
        raw = 1.0 - 0.5 * oop_ratio - 0.35 * deductible_ratio - 0.15 * worst_case_penalty
        return max(0.0, min(1.0, raw))

    def _score_plan(
        self,
        profile: UserProfile,
        comparison: PolicyComparisonItem,
        prediction: CostPrediction,
    ) -> float:
        """Compute weighted overall score in [0, 1] tailored to profile risk tolerance."""
        weights = _RISK_WEIGHTS.get(profile.risk_tolerance, _RISK_WEIGHTS["medium"])
        coverage_score = self._compute_coverage_score(comparison)
        risk_score = self._compute_risk_score(comparison, prediction)

        weighted = (
            weights["value"] * prediction.value_score
            + weights["budget"] * prediction.budget_fit_score
            + weights["coverage"] * coverage_score
            + weights["risk"] * risk_score
        )

        # Penalize plans that substantially exceed monthly budget
        if profile.monthly_budget > 0 and comparison.monthly_premium > profile.monthly_budget:
            over_ratio = (comparison.monthly_premium - profile.monthly_budget) / profile.monthly_budget
            weighted -= min(0.25, 0.22 * over_ratio)

        return round(max(0.0, min(1.0, weighted)), 4)

    def _build_pros_cons(
        self,
        comparison: PolicyComparisonItem,
        prediction: CostPrediction,
    ) -> tuple[list[str], list[str]]:
        """Extract concise pros and cons from highlights, gaps, and cost metrics."""
        pros = list(comparison.coverage_highlights[:4])
        pros.append(
            f"Estimated total annual cost of ${prediction.estimated_total_annual_cost:,.0f} "
            f"(OOP ~${prediction.estimated_oop_cost:,.0f})"
        )

        cons = list(comparison.gaps[:4])
        if prediction.worst_case_annual_cost > prediction.estimated_total_annual_cost + 3500:
            cons.append(
                f"Worst-case annual exposure reaches ${prediction.worst_case_annual_cost:,.0f}"
            )
        return pros, cons

    def _build_rationale(
        self,
        profile: UserProfile,
        comparison: PolicyComparisonItem,
        prediction: CostPrediction,
        rank: int,
    ) -> str:
        """Generate a readable recommendation rationale grounded in retrieved facts and ML costs."""
        clause_note = ""
        if comparison.matched_clauses:
            top_clause = comparison.matched_clauses[0]
            snippet = top_clause.text[:140].rstrip()
            clause_note = f" Key policy detail: \"{snippet}...\""

        return (
            f"Ranked #{rank} for a {profile.age}-year-old household of {profile.household_size} "
            f"with {profile.risk_tolerance} risk tolerance and ${profile.monthly_budget:,.0f}/mo budget. "
            f"{comparison.name} ({comparison.network_type}) carries ${prediction.annual_premium:,.0f}/yr "
            f"in premiums, an ML-estimated ${prediction.estimated_oop_cost:,.0f} in out-of-pocket costs "
            f"(${prediction.estimated_total_annual_cost:,.0f} total), and a worst-case ceiling of "
            f"${prediction.worst_case_annual_cost:,.0f}.{clause_note}"
        )

    def recommend(
        self,
        profile: UserProfile,
        comparisons: list[PolicyComparisonItem],
        cost_predictions: list[CostPrediction],
    ) -> tuple[list[PlanRecommendation], str]:
        """Rank all compared plans and synthesize an executive recommendation summary."""
        pred_by_id = {p.plan_id: p for p in cost_predictions}
        scored: list[tuple[float, PolicyComparisonItem, CostPrediction]] = []

        for comp in comparisons:
            pred = pred_by_id[comp.plan_id]
            score = self._score_plan(profile, comp, pred)
            scored.append((score, comp, pred))

        scored.sort(key=lambda item: (-item[0], item[2].estimated_total_annual_cost))

        recommendations: list[PlanRecommendation] = []
        for idx, (score, comp, pred) in enumerate(scored, start=1):
            pros, cons = self._build_pros_cons(comp, pred)
            rationale = self._build_rationale(profile, comp, pred, rank=idx)
            recommendations.append(
                PlanRecommendation(
                    plan_id=comp.plan_id,
                    plan_name=comp.name,
                    rank=idx,
                    overall_score=score,
                    estimated_total_annual_cost=pred.estimated_total_annual_cost,
                    worst_case_annual_cost=pred.worst_case_annual_cost,
                    pros=pros,
                    cons=cons,
                    rationale=rationale,
                )
            )

        if recommendations:
            top = recommendations[0]
            summary = (
                f"Top recommendation: {top.plan_name} (score {top.overall_score:.2f}) with "
                f"estimated annual total cost of ${top.estimated_total_annual_cost:,.0f} and "
                f"worst-case cap of ${top.worst_case_annual_cost:,.0f}."
            )
        else:
            summary = "No candidate health insurance plans were provided for comparison."

        return recommendations, summary

    def advise(
        self,
        profile: UserProfile,
        trap_reports: list[PolicyTrapReport],
        cost_rankings: list[PolicyCostRanking],
    ) -> PlainEnglishRecommendation:
        """Turn PolicyTrapReports and 5-year cost math into plain-English advice."""
        if not cost_rankings:
            raise ValueError("At least one PolicyCostRanking is required to generate advice.")

        report_by_name = {r.policy_name: r for r in trap_reports}
        best_cost = cost_rankings[0]
        best_report = report_by_name.get(best_cost.policy_name)

        bullets = self._build_plain_english_bullets(
            profile=profile,
            best_cost=best_cost,
            best_report=best_report,
            cost_rankings=cost_rankings,
        )
        comparison_rows = self._build_side_by_side_rows(cost_rankings, report_by_name)
        warnings = self._build_not_covered_warnings(profile, cost_rankings, report_by_name)

        city_label = profile.city or profile.city_tier or "your city"
        summary = (
            f"Best pick for a {profile.age}-year-old in {city_label}: "
            f"{best_cost.policy_name}. Over 5 years, it is projected to cost "
            f"₹{best_cost.real_5yr_expected_cost:,.0f} in total (premiums plus expected "
            f"out-of-pocket hospital bills) with a {best_cost.claim_settlement_ratio * 100:.0f}% "
            f"claim settlement rate."
        )

        return PlainEnglishRecommendation(
            best_policy=best_cost.policy_name,
            why_best_bullets=bullets,
            side_by_side_comparison=comparison_rows,
            what_is_not_covered_warnings=warnings,
            plain_english_summary=summary,
        )

    def _build_plain_english_bullets(
        self,
        profile: UserProfile,
        best_cost: PolicyCostRanking,
        best_report: PolicyTrapReport | None,
        cost_rankings: list[PolicyCostRanking],
    ) -> list[str]:
        """Generate 3-4 jargon-free bullet points explaining the top policy pick."""
        bullets: list[str] = []

        if len(cost_rankings) > 1:
            runner_up = cost_rankings[1]
            savings = runner_up.real_5yr_expected_cost - best_cost.real_5yr_expected_cost
            bullets.append(
                f"Lowest 5-year total cost: ₹{best_cost.real_5yr_expected_cost:,.0f} "
                f"(saves ₹{savings:,.0f} compared to {runner_up.policy_name}, even if its "
                f"yearly premium looks higher upfront)."
            )
        else:
            bullets.append(
                f"Projected 5-year total cost is ₹{best_cost.real_5yr_expected_cost:,.0f}, "
                f"including ₹{best_cost.annual_premium:,.0f}/year in premiums."
            )

        if best_report is not None:
            room_text = best_report.room_rent_limit
            copay = best_report.copay_percent
            if copay == 0 and "no" in room_text.lower():
                bullets.append(
                    "No surprise hospital bill cuts: there is no daily room rent limit and "
                    "0% co-pay, so you do not have to split the bill with the insurer."
                )
            else:
                copay_str = f"{copay:.0f}%" if isinstance(copay, (int, float)) else str(copay)
                bullets.append(
                    f"Hospital room & bill sharing: room limit is '{room_text}' and your "
                    f"out-of-pocket share (co-pay) is {copay_str}."
                )

        bullets.append(
            f"Reliable claim payouts: {best_cost.claim_settlement_ratio * 100:.0f}% of claims "
            f"are settled ({best_cost.reliability_risk_label} reliability risk)."
        )

        if best_report is not None:
            wait = best_report.waiting_period_years
            peds = ", ".join(profile.pre_existing_conditions)
            wait_str = (
                f"{wait:g} year(s)" if isinstance(wait, (int, float)) else str(wait)
            )
            cons_str = (
                "Everyday hospital supplies (gloves, syringes, masks) are covered."
                if best_report.consumables_covered is True
                else "Everyday hospital supplies (consumables) are NOT covered."
                if best_report.consumables_covered is False
                else "Consumables coverage is not specified in the policy pages checked."
            )
            if peds:
                bullets.append(
                    f"Existing conditions ({peds}) are covered after a {wait_str} waiting "
                    f"period. {cons_str}"
                )
            else:
                bullets.append(
                    f"Pre-existing condition wait is {wait_str}. {cons_str}"
                )

        return bullets[:4]

    def _build_side_by_side_rows(
        self,
        cost_rankings: list[PolicyCostRanking],
        report_by_name: dict[str, PolicyTrapReport],
    ) -> list[TrapComparisonRow]:
        """Build a clean side-by-side comparison table across all ranked policies."""
        rows: list[TrapComparisonRow] = []
        for cost in cost_rankings:
            report = report_by_name.get(cost.policy_name)
            premium_str = f"₹{cost.annual_premium:,.0f}"
            room_str = report.room_rent_limit if report else "Not specified"
            copay_val = report.copay_percent if report else "Not specified"
            copay_str = (
                f"{copay_val:g}%" if isinstance(copay_val, (int, float)) else str(copay_val)
            )
            wait_val = report.waiting_period_years if report else "Not specified"
            wait_str = (
                f"{wait_val:g} yrs" if isinstance(wait_val, (int, float)) else str(wait_val)
            )
            cons_val = report.consumables_covered if report else "Not specified"
            cons_str = (
                "Yes"
                if cons_val is True
                else "No"
                if cons_val is False
                else "Not specified"
            )
            sublimits = list(report.disease_sublimits) if report else ["Not specified"]

            rows.append(
                TrapComparisonRow(
                    policy_name=cost.policy_name,
                    rank=cost.rank,
                    annual_premium=premium_str,
                    real_5yr_expected_cost=f"₹{cost.real_5yr_expected_cost:,.0f}",
                    claim_settlement_ratio=f"{cost.claim_settlement_ratio * 100:.0f}%",
                    room_rent_limit=room_str,
                    copay_percent=copay_str,
                    waiting_period_years=wait_str,
                    consumables_covered=cons_str,
                    disease_sublimits=sublimits,
                )
            )
        return rows

    def _build_not_covered_warnings(
        self,
        profile: UserProfile,
        cost_rankings: list[PolicyCostRanking],
        report_by_name: dict[str, PolicyTrapReport],
    ) -> list[str]:
        """Compile a clear 'What is NOT covered' warning list without legal jargon."""
        warnings: list[str] = []
        peds = ", ".join(profile.pre_existing_conditions)

        for cost in cost_rankings:
            report = report_by_name.get(cost.policy_name)
            if report is None:
                continue
            name = report.policy_name

            if isinstance(report.waiting_period_years, (int, float)) and report.waiting_period_years > 0:
                cond_note = f" (including {peds})" if peds else ""
                warnings.append(
                    f"{name}: Any existing health condition{cond_note} is NOT covered during "
                    f"the first {report.waiting_period_years:g} year(s)."
                )

            if report.consumables_covered is False:
                warnings.append(
                    f"{name}: Everyday hospital supplies (gloves, syringes, masks, PPE kits) "
                    "are NOT covered and must be paid out of pocket."
                )

            if isinstance(report.copay_percent, (int, float)) and report.copay_percent > 0:
                warnings.append(
                    f"{name}: You must pay {report.copay_percent:g}% of every hospital bill "
                    "yourself (mandatory co-pay)."
                )

            room_lower = report.room_rent_limit.lower()
            if room_lower not in {"not specified"} and "no" not in room_lower:
                warnings.append(
                    f"{name}: Room choice is limited to '{report.room_rent_limit}'. Picking a "
                    "higher-category room will reduce the rest of your claim payout too."
                )

            for sublimit in report.disease_sublimits:
                if "no sub-limit" not in sublimit.lower() and sublimit != "Not specified":
                    warnings.append(
                        f"{name}: {sublimit} — any hospital bill above this cap is NOT covered."
                    )

            if (
                report.room_rent_limit == "Not specified"
                or report.copay_percent == "Not specified"
                or report.waiting_period_years == "Not specified"
                or report.consumables_covered == "Not specified"
            ):
                warnings.append(
                    f"{name}: Some coverage limits were not specified in the scanned pages; "
                    "confirm the full policy schedule with the insurer before buying."
                )

        if not warnings:
            warnings.append(
                "No major hidden exclusions were flagged in the scanned pages, though standard "
                "30-day initial waiting periods and cosmetic/non-medical exclusions still apply."
            )

        return warnings
