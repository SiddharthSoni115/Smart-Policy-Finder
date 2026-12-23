"""Generate 3 realistic Indian health insurance policy PDFs using ReportLab."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFError, TTFont
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "policies"

UNICODE_FONT_CANDIDATES: tuple[tuple[str, str], ...] = (
    (
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    ),
    ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/SFNS.ttf"),
    ("/System/Library/Fonts/Geneva.ttf", "/System/Library/Fonts/Geneva.ttf"),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    (
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ),
)


@dataclass(frozen=True)
class PolicySpec:
    """Structured content definition for a sample Indian health insurance policy PDF."""

    filename: str
    insurer: str
    policy_name: str
    uin: str
    tagline: str
    accent_hex: str
    sum_insured: str
    annual_premium: str
    co_pay: str
    room_rent_limit: str
    icu_limit: str
    ped_waiting_period: str
    initial_waiting_period: str
    specific_disease_waiting: str
    consumables_coverage: str
    cataract_sublimit: str
    pre_post_hosp: str
    no_claim_bonus: str
    restoration_benefit: str
    network_hospitals: str
    tpa_name: str
    schedule_notes: str
    sections: Sequence[tuple[str, Sequence[str]]]


def _configure_fonts() -> tuple[str, str, str]:
    """Register a Unicode TTF font pair that actually contains the Rupee glyph (U+20B9).

    Falls back to built-in Helvetica with ``Rs. `` if no compatible font is available.
    Returns `(body_font, bold_font, currency_symbol)`.
    """
    for regular_str, bold_str in UNICODE_FONT_CANDIDATES:
        regular_path = Path(regular_str)
        bold_path = Path(bold_str)
        if not regular_path.exists():
            continue
        try:
            regular_font = TTFont("PolicyUnicode", str(regular_path))
            if 0x20B9 not in regular_font.face.charToGlyph:
                continue
            pdfmetrics.registerFont(regular_font)
            bold_name = "PolicyUnicode"
            if bold_path.exists() and bold_path != regular_path:
                bold_font = TTFont("PolicyUnicodeBold", str(bold_path))
                if 0x20B9 in bold_font.face.charToGlyph:
                    pdfmetrics.registerFont(bold_font)
                    bold_name = "PolicyUnicodeBold"
        except (OSError, TTFError):
            # Skip unreadable or unsupported font files and try next candidate.
            continue
        return "PolicyUnicode", bold_name, "₹"
    return "Helvetica", "Helvetica-Bold", "Rs. "


def _build_policies(rs: str) -> list[PolicySpec]:
    """Create specifications for the 3 Indian sample policies."""
    return [
        PolicySpec(
            filename="Policy_A_BudgetCare.pdf",
            insurer="Arogya Raksha General Insurance Ltd.",
            policy_name="BudgetCare Essential Health Policy",
            uin="ARGHIP26012V012526",
            tagline="Affordable Base Hospitalization Protection (Sample Document)",
            accent_hex="#1E4E79",
            sum_insured=f"{rs}5,00,000",
            annual_premium=f"{rs}15,000/yr (excl. GST)",
            co_pay="20% mandatory on all admissible claims",
            room_rent_limit=f"{rs}5,000/day (1% of Sum Insured)",
            icu_limit=f"{rs}10,000/day (2% of Sum Insured)",
            ped_waiting_period="4 years (48 months continuous coverage)",
            initial_waiting_period="30 days (except accidental hospitalization)",
            specific_disease_waiting="2 years (24 months)",
            consumables_coverage="Excluded (IRDAI List I non-medical items not payable)",
            cataract_sublimit=f"{rs}25,000 per eye (max {rs}50,000 per policy year)",
            pre_post_hosp="30 days pre-hospitalization / 60 days post-hospitalization",
            no_claim_bonus="10% of base Sum Insured per claim-free year (up to 50%)",
            restoration_benefit="Not included",
            network_hospitals="6,500+ empanelled hospitals across India",
            tpa_name="MediAssist Health TPA Services Pvt. Ltd.",
            schedule_notes=(
                "Policyholder bears a mandatory 20% co-payment on every claim. "
                "Room upgrades above Rs. 5,000/day attract proportionate deduction."
            ).replace("Rs. ", rs),
            sections=[
                (
                    "1. Policy Overview & Key Benefits",
                    [
                        (
                            f"BudgetCare Essential is an indemnity health insurance plan "
                            f"designed for budget-conscious individuals seeking core "
                            f"in-patient hospitalization coverage at an annual premium of "
                            f"{rs}15,000/yr for a base Sum Insured of {rs}5,00,000."
                        ),
                        (
                            "In-patient hospitalization requires a minimum stay of 24 "
                            "consecutive hours, except for listed daycare procedures and "
                            "accidental emergency admissions."
                        ),
                        (
                            f"Annual preventive health check-up is reimbursed up to "
                            f"{rs}1,500 once every two claim-free policy years."
                        ),
                    ],
                ),
                (
                    "2. Room Rent, ICU Cap & Proportionate Deduction",
                    [
                        (
                            f"Room rent (including boarding and nursing charges) is capped "
                            f"at {rs}5,000/day (1% of Sum Insured). Intensive Care Unit "
                            f"(ICU/ICCU) charges are capped at {rs}10,000/day."
                        ),
                        (
                            f"Proportionate Deduction Clause: If the Insured selects a "
                            f"hospital room costing more than {rs}5,000/day, all associated "
                            f"medical expenses (surgeon fees, doctor visits, OT charges, "
                            f"and diagnostics) shall be payable only in the ratio of "
                            f"{rs}5,000 divided by the actual daily room rent incurred."
                        ),
                    ],
                ),
                (
                    "3. Co-Payment & Out-of-Pocket Responsibility",
                    [
                        (
                            "A mandatory 20% co-payment applies to every admissible claim "
                            "across all network and non-network hospitals regardless of age "
                            "or city tier. The insurer pays 80% of the approved claim amount "
                            "after applying sub-limits, room rent caps, and exclusions."
                        ),
                        (
                            f"Illustrative Example: For an approved {rs}1,00,000 claim within "
                            f"the room rent cap, the insurer pays {rs}80,000 and the "
                            f"policyholder pays {rs}20,000 plus excluded consumables."
                        ),
                    ],
                ),
                (
                    "4. Waiting Periods",
                    [
                        (
                            "Initial Waiting Period: 30 days from policy inception for all "
                            "illnesses other than accidental injuries."
                        ),
                        (
                            "Pre-Existing Disease (PED) Waiting Period: 4 years (48 months) "
                            "of continuous coverage without break before conditions diagnosed "
                            "or treated prior to policy inception become payable."
                        ),
                        (
                            "Specified Diseases / Slow-Growing Conditions: 2-year waiting "
                            "period applies to cataract, hernia, piles, hydrocele, "
                            "sinusitis, joint replacement (non-accidental), and kidney stones."
                        ),
                    ],
                ),
                (
                    "5. Sub-Limits & Covered Procedures",
                    [
                        (
                            f"Cataract Surgery: Sub-limited to {rs}25,000 per eye per policy "
                            f"year (after the 2-year waiting period)."
                        ),
                        (
                            f"Emergency Road Ambulance: Covered up to {rs}1,500 per "
                            f"hospitalization. Daycare procedures: 140+ listed procedures "
                            f"requiring less than 24 hours stay are covered subject to the "
                            f"20% co-pay."
                        ),
                        (
                            "AYUSH In-Patient Treatment: Reimbursed up to 25% of Sum Insured "
                            "at government or NABH-accredited AYUSH hospitals."
                        ),
                    ],
                ),
                (
                    "6. Consumables & Major Exclusions",
                    [
                        (
                            "Consumables Excluded: Non-medical and disposable items under "
                            "IRDAI List I (gloves, masks, PPE kits, syringes, IV sets, "
                            "cotton, gauze, surgical tape, bandages, thermometers, gowns, "
                            "and admission/administrative charges) are strictly excluded "
                            "and must be borne out-of-pocket by the policyholder."
                        ),
                        (
                            "Permanent Exclusions: Cosmetic or plastic surgery (unless "
                            "reconstructive after accident), dental treatment unless caused "
                            "by accident, maternity and newborn expenses, fertility/IVF, "
                            "out-patient (OPD) consultations, spectacles/contact lenses, "
                            "self-inflicted injuries, and substance-abuse-related treatments."
                        ),
                    ],
                ),
                (
                    "7. Claims Procedure & Policy Conditions",
                    [
                        (
                            "Cashless Hospitalization: Notify the TPA at least 48 hours "
                            "prior to planned admission or within 24 hours of emergency "
                            "admission at any of 6,500+ network hospitals."
                        ),
                        (
                            "Reimbursement Claims: Submit original bills, discharge "
                            "summary, diagnostic reports, and claim form within 15 days "
                            "of discharge."
                        ),
                        (
                            "Free-Look Period: 30 days from receipt of the policy document. "
                            "Lifelong renewability is guaranteed subject to timely renewal. "
                            "Tax deduction eligibility applies under Section 80D of the "
                            "Income Tax Act, 1961 (as amended)."
                        ),
                    ],
                ),
            ],
        ),
        PolicySpec(
            filename="Policy_B_ShieldPlus.pdf",
            insurer="VedaSure Health Insurance Co. Ltd.",
            policy_name="ShieldPlus Comprehensive Health Plan",
            uin="VEDHIP26045V022526",
            tagline="Zero Co-Pay, No Room Cap & Full Consumables Cover (Sample Document)",
            accent_hex="#146C43",
            sum_insured=f"{rs}10,00,000",
            annual_premium=f"{rs}22,000/yr (excl. GST)",
            co_pay="0% co-pay (100% admissible claim payable)",
            room_rent_limit="No room rent cap (any room category incl. suite)",
            icu_limit="Actuals up to Sum Insured (no daily cap)",
            ped_waiting_period="2 years (24 months continuous coverage)",
            initial_waiting_period="30 days (except accidental hospitalization)",
            specific_disease_waiting="2 years (24 months)",
            consumables_coverage="Included (IRDAI List I non-medical consumables covered)",
            cataract_sublimit="No sub-limit (payable up to Sum Insured)",
            pre_post_hosp="60 days pre-hospitalization / 180 days post-hospitalization",
            no_claim_bonus="25% bonus per claim-free year (up to 100% of Sum Insured)",
            restoration_benefit="100% automatic restoration once per policy year",
            network_hospitals="12,500+ cashless hospitals across India",
            tpa_name="In-House Claims Desk (Zero TPA Delay)",
            schedule_notes=(
                "Comprehensive tier with 0% co-pay, no room rent capping, no proportionate "
                "deductions, and built-in coverage for surgical and hospital consumables."
            ),
            sections=[
                (
                    "1. Policy Overview & Key Benefits",
                    [
                        (
                            f"ShieldPlus Comprehensive is a flagship indemnity plan priced "
                            f"at {rs}22,000/yr for a {rs}10,00,000 Sum Insured, designed to "
                            f"minimize unexpected out-of-pocket hospital bills."
                        ),
                        (
                            f"Annual preventive health check-up is included from Year 1 up "
                            f"to {rs}5,000 per insured adult regardless of claim history."
                        ),
                        (
                            "Automatic Restoration Benefit: 100% of base Sum Insured is "
                            "restored once in a policy year for unrelated or subsequent "
                            "hospitalizations when base cover is exhausted."
                        ),
                    ],
                ),
                (
                    "2. Room Rent & ICU Coverage (No Capping)",
                    [
                        (
                            "No Room Rent Cap: The Insured may choose any room category "
                            "including single private AC room, deluxe room, or suite, up to "
                            "the available Sum Insured."
                        ),
                        (
                            "No Proportionate Deduction: Because no room rent limit applies, "
                            "associated surgeon fees, anesthetist charges, OT fees, and "
                            "diagnostics are paid in full without proportionate deductions."
                        ),
                        (
                            "ICU / ICCU expenses are payable at actuals up to the Sum "
                            "Insured with zero daily sub-limits."
                        ),
                    ],
                ),
                (
                    "3. Zero Co-Payment Guarantee",
                    [
                        (
                            "0% Co-Pay: ShieldPlus levies zero mandatory co-payment across "
                            "all age bands, hospital tiers, and zones in India."
                        ),
                        (
                            f"Illustrative Example: For an approved {rs}2,50,000 claim "
                            f"including {rs}22,000 of covered consumables, the insurer pays "
                            f"the full {rs}2,50,000 directly via cashless settlement."
                        ),
                    ],
                ),
                (
                    "4. Waiting Periods",
                    [
                        (
                            "Initial Waiting Period: 30 days from policy start for non-"
                            "accidental illnesses."
                        ),
                        (
                            "Pre-Existing Disease (PED) Waiting Period: Shortened 2-year "
                            "(24 months) continuous waiting period for declared pre-existing "
                            "conditions including diabetes, hypertension, thyroid, and asthma."
                        ),
                        (
                            "Specified Disease Waiting Period: 24 months for listed slow-"
                            "growing illnesses such as cataract, hernia, joint replacement, "
                            "and kidney/gall bladder stones."
                        ),
                    ],
                ),
                (
                    "5. Consumables Included & Modern Treatments",
                    [
                        (
                            "Consumables Included (Built-In Rider): All essential non-"
                            "medical and disposable hospital items listed in IRDAI List I "
                            "(gloves, PPE kits, syringes, IV cannulas, surgical drapes, "
                            "sutures, gauze, masks, gowns, nebulizer kits, catheters, "
                            "oxygen masks, and bandages) are fully covered up to the Sum "
                            "Insured without extra charge."
                        ),
                        (
                            "Modern Treatments Covered: Robotic surgeries, oral "
                            "chemotherapy, immunotherapy, balloon sinuplasty, stereotactic "
                            "radio-surgeries, and deep brain stimulation are covered up to "
                            "the Sum Insured without disease sub-limits."
                        ),
                        (
                            f"No sub-limit applies to cataract surgery (payable at actuals "
                            f"after the 2-year waiting period). Road ambulance covered up to "
                            f"{rs}5,000 per hospitalization; air ambulance up to {rs}1,50,000."
                        ),
                    ],
                ),
                (
                    "6. Major Exclusions",
                    [
                        (
                            "Permanent Exclusions: Purely cosmetic surgery, dental care "
                            "unrelated to accident, weight-loss/aesthetic procedures, "
                            "unproven experimental therapies, intentional self-injury, "
                            "alcohol/drug rehabilitation, war or nuclear perils, and "
                            "routine OPD consultations unless added by endorsement."
                        ),
                        (
                            "Maternity & Newborn Cover is not part of the base plan and "
                            "requires a separate optional rider."
                        ),
                    ],
                ),
                (
                    "7. Claims Procedure & Policyholder Rights",
                    [
                        (
                            "Direct In-House Cashless Desk: 90-minute target pre-"
                            "authorization at 12,500+ network hospitals across India. "
                            "Reimbursement claims may be filed within 30 days of discharge."
                        ),
                        (
                            "Free-Look Period: 30 days from receipt of policy documents. "
                            "Portability and migration benefits are available per IRDAI "
                            "guidelines, with guaranteed lifelong renewability and Section "
                            "80D tax benefits."
                        ),
                    ],
                ),
            ],
        ),
        PolicySpec(
            filename="Policy_C_MidGuard.pdf",
            insurer="NavaBharath General Insurance Ltd.",
            policy_name="MidGuard Balanced Care Policy",
            uin="NAVHIP26089V012526",
            tagline="Balanced Coverage with Private Room & Moderate Co-Pay (Sample Document)",
            accent_hex="#8A5300",
            sum_insured=f"{rs}7,50,000",
            annual_premium=f"{rs}18,500/yr (excl. GST)",
            co_pay="10% co-payment on admissible claims",
            room_rent_limit="Single private AC room (standard category)",
            icu_limit="Actuals up to Sum Insured (no daily cap)",
            ped_waiting_period="3 years (36 months continuous coverage)",
            initial_waiting_period="30 days (except accidental hospitalization)",
            specific_disease_waiting="2 years (24 months)",
            consumables_coverage="Excluded (except implants/prostheses used in surgery)",
            cataract_sublimit=f"{rs}40,000 per eye (max {rs}80,000 per policy year)",
            pre_post_hosp="45 days pre-hospitalization / 90 days post-hospitalization",
            no_claim_bonus="15% of base Sum Insured per claim-free year (up to 75%)",
            restoration_benefit="100% restoration for unrelated illnesses once per year",
            network_hospitals="9,200+ cashless network hospitals across India",
            tpa_name="HealthIndia TPA Services Pvt. Ltd.",
            schedule_notes=(
                "Balanced mid-tier plan offering single private AC room eligibility, "
                "10% co-pay, 3-year PED wait, and a Rs. 40,000 cataract sub-limit per eye."
            ).replace("Rs. ", rs),
            sections=[
                (
                    "1. Policy Overview & Key Benefits",
                    [
                        (
                            f"MidGuard Balanced Care bridges affordability and comfort at "
                            f"an annual premium of {rs}18,500/yr for a {rs}7,50,000 Sum "
                            f"Insured. It includes 45 days pre-hospitalization, 90 days "
                            f"post-hospitalization, and all daycare procedures."
                        ),
                        (
                            f"Preventive Health Check-Up: Reimbursed up to {rs}2,500 every "
                            f"claim-free policy year. AYUSH in-patient treatment is covered "
                            f"up to 50% of Sum Insured at accredited facilities."
                        ),
                    ],
                ),
                (
                    "2. Room Rent Eligibility & Upgrade Rules",
                    [
                        (
                            "Room Rent Cap: Single private AC room (lowest category of "
                            "standard private room available at the treating hospital). "
                            "ICU / ICCU expenses are payable at actuals up to Sum Insured."
                        ),
                        (
                            "Proportionate Deduction on Upgrades: If the Insured chooses "
                            "a deluxe room, executive suite, or higher category than the "
                            "eligible single private AC room, room rent and associated "
                            "doctor/surgeon/OT charges are payable proportionately based on "
                            "the eligible standard single private AC room tariff."
                        ),
                    ],
                ),
                (
                    "3. Co-Payment Terms",
                    [
                        (
                            "A 10% co-payment applies to every admissible claim after "
                            "applying eligible room tariffs and disease sub-limits. "
                            "Co-payment applies equally to cashless and reimbursement "
                            "claims."
                        ),
                        (
                            f"Illustrative Example: For an approved {rs}1,50,000 claim in "
                            f"a single private AC room, the insurer pays {rs}1,35,000 and "
                            f"the policyholder pays {rs}15,000 plus non-payable consumables."
                        ),
                    ],
                ),
                (
                    "4. Waiting Periods",
                    [
                        (
                            "Initial Waiting Period: 30 days from policy inception for all "
                            "illnesses excluding accidental injuries."
                        ),
                        (
                            "Pre-Existing Disease (PED) Waiting Period: 3 years (36 months) "
                            "of continuous coverage without break."
                        ),
                        (
                            "Specified Diseases Waiting Period: 24 months for cataract, "
                            "hernia, piles, sinusitis, hysterectomy, joint replacement, "
                            "and benign prostatic hypertrophy."
                        ),
                    ],
                ),
                (
                    "5. Sub-Limits & Cataract Limit",
                    [
                        (
                            f"Cataract Sub-Limit: Strictly capped at {rs}40,000 per eye "
                            f"(maximum {rs}80,000 per policy year), inclusive of intraocular "
                            f"lens (IOL), surgeon fees, OT charges, and nursing. Any amount "
                            f"exceeding {rs}40,000 per eye plus applicable 10% co-pay is "
                            f"borne by the policyholder."
                        ),
                        (
                            f"Road Ambulance: Covered up to {rs}3,000 per hospitalization. "
                            f"Organ donor hospitalization expenses are covered up to the "
                            f"Sum Insured excluding screening and pre/post-harvesting."
                        ),
                    ],
                ),
                (
                    "6. Consumables & Exclusions",
                    [
                        (
                            "Consumables Excluded: Routine IRDAI List I disposable and "
                            "non-medical items (gloves, syringes, masks, PPE kits, gauze, "
                            "thermometers, gowns, admission kits, and administrative fees) "
                            "are not payable. Essential internal surgical implants (e.g., "
                            "stents, pacemakers, orthopaedic screws) remain covered subject "
                            "to policy limits."
                        ),
                        (
                            "Permanent Exclusions: Cosmetic surgery, non-accidental dental "
                            "care, routine OPD, fertility/IVF, maternity (unless added via "
                            "rider), experimental therapies, intentional self-harm, and "
                            "conditions caused by substance abuse."
                        ),
                    ],
                ),
                (
                    "7. Claims Procedure & Grievance Redressal",
                    [
                        (
                            "Cashless claims at 9,200+ network hospitals require intimation "
                            "48 hours before planned hospitalization or within 24 hours of "
                            "emergency admission. Reimbursement submissions are due within "
                            "20 days of hospital discharge."
                        ),
                        (
                            "Free-Look Period: 30 days. Guaranteed lifelong renewability. "
                            "Unresolved grievances may be escalated to the Insurance "
                            "Ombudsman under IRDAI Protection of Policyholders' Interests "
                            "Regulations. Eligible for Section 80D income tax deductions."
                        ),
                    ],
                ),
            ],
        ),
    ]


def _render_policy_pdf(spec: PolicySpec, output_path: Path, body_font: str, bold_font: str) -> None:
    """Render a single policy specification into a styled PDF."""
    accent = colors.HexColor(spec.accent_hex)
    light_bg = colors.HexColor("#F4F6F9")
    border_col = colors.HexColor("#CBD5E1")
    text_dark = colors.HexColor("#1E293B")
    text_muted = colors.HexColor("#64748B")

    def draw_header_footer(canvas, doc) -> None:  # type: ignore[no-untyped-def]
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(accent)
        canvas.rect(0, height - 10 * mm, width, 10 * mm, fill=1, stroke=0)

        canvas.setFont(bold_font, 8)
        canvas.setFillColor(colors.white)
        canvas.drawString(16 * mm, height - 6.8 * mm, f"{spec.insurer}  |  {spec.policy_name}")
        canvas.drawRightString(width - 16 * mm, height - 6.8 * mm, f"UIN: {spec.uin}")

        canvas.setStrokeColor(border_col)
        canvas.setLineWidth(0.5)
        canvas.line(16 * mm, 13 * mm, width - 16 * mm, 13 * mm)
        canvas.setFont(body_font, 7.5)
        canvas.setFillColor(text_muted)
        canvas.drawString(
            16 * mm,
            8.5 * mm,
            "Sample Policy Wording for Smart Policy Finder (Illustrative Demo Only - Not Live Offer)",
        )
        canvas.drawRightString(width - 16 * mm, 8.5 * mm, f"Page {doc.page}")
        canvas.restoreState()

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PolicyTitle",
        parent=base_styles["Heading1"],
        fontName=bold_font,
        fontSize=19,
        leading=23,
        textColor=accent,
        spaceAfter=2,
    )
    subtitle_style = ParagraphStyle(
        "PolicySubtitle",
        parent=base_styles["Normal"],
        fontName=body_font,
        fontSize=10,
        leading=13,
        textColor=text_muted,
        spaceAfter=8,
    )
    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=base_styles["Heading2"],
        fontName=bold_font,
        fontSize=11.5,
        leading=15,
        textColor=accent,
        spaceBefore=11,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "PolicyBody",
        parent=base_styles["Normal"],
        fontName=body_font,
        fontSize=9.3,
        leading=13.5,
        textColor=text_dark,
        spaceAfter=5,
    )
    label_style = ParagraphStyle(
        "TableLabel",
        parent=body_style,
        fontName=bold_font,
        fontSize=8.6,
        leading=11.5,
        textColor=text_dark,
    )
    val_style = ParagraphStyle(
        "TableVal",
        parent=body_style,
        fontName=body_font,
        fontSize=8.6,
        leading=11.5,
        textColor=text_dark,
    )
    note_style = ParagraphStyle(
        "NoteStyle",
        parent=body_style,
        fontName=body_font,
        fontSize=8.5,
        leading=12,
        textColor=text_dark,
    )

    story = [
        Paragraph(spec.policy_name, title_style),
        Paragraph(f"{spec.insurer}  •  {spec.tagline}", subtitle_style),
        HRFlowable(width="100%", thickness=1.5, color=accent, spaceAfter=8),
        Paragraph("Policy Benefit Schedule (At a Glance)", section_heading),
    ]

    schedule_rows = [
        ("Sum Insured (Base)", spec.sum_insured),
        ("Annual Premium", spec.annual_premium),
        ("Co-Payment", spec.co_pay),
        ("Room Rent Limit", spec.room_rent_limit),
        ("ICU / ICCU Limit", spec.icu_limit),
        ("PED Waiting Period", spec.ped_waiting_period),
        ("Initial Waiting Period", spec.initial_waiting_period),
        ("Specific Disease Waiting", spec.specific_disease_waiting),
        ("Consumables Coverage", spec.consumables_coverage),
        ("Cataract Sub-Limit", spec.cataract_sublimit),
        ("Pre / Post Hospitalization", spec.pre_post_hosp),
        ("No Claim Bonus (NCB)", spec.no_claim_bonus),
        ("Restoration Benefit", spec.restoration_benefit),
        ("Cashless Network", spec.network_hospitals),
        ("Claims Administrator (TPA)", spec.tpa_name),
    ]

    table_data = [[Paragraph(k, label_style), Paragraph(v, val_style)] for k, v in schedule_rows]
    schedule_table = Table(table_data, colWidths=[56 * mm, 122 * mm], repeatRows=0)
    schedule_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), light_bg),
                ("ROWBACKGROUNDS", (1, 0), (1, -1), [colors.white, colors.HexColor("#FAFBFD")]),
                ("GRID", (0, 0), (-1, -1), 0.5, border_col),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    story.append(schedule_table)
    story.append(Spacer(1, 5))

    callout = Table(
        [[Paragraph(f"Key Takeaway: {spec.schedule_notes}", note_style)]],
        colWidths=[178 * mm],
    )
    callout.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EEF2F6")),
                ("LINEBEFORE", (0, 0), (0, -1), 3, accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(callout)

    for heading, paragraphs in spec.sections:
        story.append(Paragraph(heading, section_heading))
        for text in paragraphs:
            story.append(Paragraph(text, body_style))

    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.5, color=border_col, spaceAfter=4))
    story.append(
        Paragraph(
            f"Issued by {spec.insurer} (UIN: {spec.uin}). This PDF is synthetically generated "
            "for evaluating the Smart Policy Finder multi-agent comparison pipeline.",
            ParagraphStyle(
                "Disclaimer",
                parent=body_style,
                fontSize=8,
                textColor=text_muted,
            ),
        )
    )

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=spec.policy_name,
        author=spec.insurer,
    )
    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)


def generate_sample_policies(output_dir: Path = OUTPUT_DIR) -> list[Path]:
    """Generate all 3 sample Indian health insurance PDFs into `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    body_font, bold_font, rs = _configure_fonts()
    generated: list[Path] = []
    for spec in _build_policies(rs):
        target = output_dir / spec.filename
        _render_policy_pdf(spec, target, body_font=body_font, bold_font=bold_font)
        generated.append(target)
    return generated


def main() -> None:
    paths = generate_sample_policies()
    for path in paths:
        print(f"Generated {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
