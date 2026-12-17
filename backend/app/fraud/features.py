"""
Turns a claim from our app into the same features the fraud model was trained on.

The model is trained on the Kaggle "Vehicle Claim Fraud Detection" dataset
(fraud_oracle.csv). That dataset stores most values as text bands, for example
Days_Policy_Accident = "8 to 15". This module converts our app's real values
(dates, rupee amounts, booleans) into those exact bands, so a claim submitted
in the app can be scored by a model trained on real data.

Assumptions (state these in the report):
- Vehicle price and deductible bands in the dataset are in US dollars. We map
  Indian insured values (IDV) and deductibles to the dataset's bands by relative
  tier (budget, mid, premium), not by currency conversion.
- Sex and MaritalStatus are deliberately NOT used, for fairness.
"""

from __future__ import annotations

from datetime import date

# Columns the model uses, in a fixed order (training and inference must match)
FEATURES = [
    "Days_Policy_Accident",
    "Days_Policy_Claim",
    "PastNumberOfClaims",
    "AgeOfVehicle",
    "AgeOfPolicyHolder",
    "BasePolicy",
    "VehicleCategory",
    "VehiclePrice",
    "Deductible",
    "AccidentArea",
    "Fault",
    "PoliceReportFiled",
    "WitnessPresent",
    "AddressChange_Claim",
    "Month",
    "DayOfWeek",
    "MonthClaimed",
    "DayOfWeekClaimed",
]

# Calendar columns: may be patterns of the US dataset rather than real fraud signals.
# Train with --no-calendar to compare a model without them.
CALENDAR_FEATURES = ["Month", "DayOfWeek", "MonthClaimed", "DayOfWeekClaimed"]

# Columns dropped on purpose, and why (printed by the training script)
EXCLUDED = {
    "Sex": "fairness: not used to judge fraud",
    "MaritalStatus": "fairness: not used to judge fraud",
    "Age": "replaced by AgeOfPolicyHolder band (Age has zeros for unknown)",
    "PolicyNumber": "identifier, no signal",
    "RepNumber": "identifier, no signal",
    "Year": "record year, would not generalise",
    "Make": "US car brands; Indian brands are not in the data",
    "PolicyType": "duplicate of VehicleCategory + BasePolicy",
    "WeekOfMonth": "weak calendar detail",
    "WeekOfMonthClaimed": "weak calendar detail",
    "DriverRating": "meaning not documented",
    "NumberOfSuppliments": "meaning not documented",
    "AgentType": "not collected by our app",
    "NumberOfCars": "not collected by our app",
}

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# Our policy types -> dataset BasePolicy
BASE_POLICY = {
    "comprehensive": "All Perils",
    "own_damage": "Collision",
    "third_party": "Liability",
}


def days_band(days: int) -> str:
    """Days between policy start and accident (or claim)."""
    if days <= 0:
        return "none"
    if days <= 7:
        return "1 to 7"
    if days <= 15:
        return "8 to 15"
    if days <= 30:
        return "15 to 30"
    return "more than 30"


def past_claims_band(n: int) -> str:
    if n <= 0:
        return "none"
    if n == 1:
        return "1"
    if n <= 4:
        return "2 to 4"
    return "more than 4"


def vehicle_age_band(years: int) -> str:
    if years <= 1:
        return "new"
    if years <= 7:
        return f"{years} years"
    return "more than 7"


def holder_age_band(age: int) -> str:
    if age <= 17:
        return "16 to 17"
    if age <= 20:
        return "18 to 20"
    if age <= 25:
        return "21 to 25"
    if age <= 30:
        return "26 to 30"
    if age <= 35:
        return "31 to 35"
    if age <= 40:
        return "36 to 40"
    if age <= 50:
        return "41 to 50"
    if age <= 65:
        return "51 to 65"
    return "over 65"


def vehicle_price_band(idv_inr: float) -> str:
    """Relative price tier of the vehicle, from its insured value in rupees."""
    lakh = idv_inr / 100_000
    if lakh < 5:
        return "less than 20000"
    if lakh < 8:
        return "20000 to 29000"
    if lakh < 12:
        return "30000 to 39000"
    if lakh < 20:
        return "40000 to 59000"
    if lakh < 30:
        return "60000 to 69000"
    return "more than 69000"


def deductible_band(deductible_inr: float) -> int:
    """Relative deductible tier (dataset values are 300, 400, 500, 700)."""
    if deductible_inr <= 1000:
        return 300
    if deductible_inr <= 2000:
        return 400
    if deductible_inr <= 3500:
        return 500
    return 700


def address_change_band(changed_on: date | None, claim_date: date) -> str:
    if changed_on is None:
        return "no change"
    months = (claim_date.year - changed_on.year) * 12 + (claim_date.month - changed_on.month)
    if months < 6:
        return "under 6 months"
    if months < 24:
        return "1 year"
    if months < 48:
        return "2 to 3 years"
    if months <= 96:
        return "4 to 8 years"
    return "no change"


def yes_no(value: bool | None) -> str:
    return "Yes" if value else "No"


def claim_to_features(
    *,
    policy_start: date,
    accident_date: date,
    claim_date: date,
    past_claims: int,
    vehicle_year: int,
    holder_birth_date: date,
    policy_type: str,
    vehicle_category: str,
    insured_value_inr: float,
    deductible_inr: float,
    accident_area: str,
    fault: str,
    police_report_filed: bool | None,
    witness_present: bool | None,
    address_changed_on: date | None,
) -> dict:
    """Build one row of model features from app data."""
    holder_age = claim_date.year - holder_birth_date.year - (
        (claim_date.month, claim_date.day) < (holder_birth_date.month, holder_birth_date.day)
    )
    return {
        "Days_Policy_Accident": days_band((accident_date - policy_start).days),
        "Days_Policy_Claim": days_band((claim_date - policy_start).days),
        "PastNumberOfClaims": past_claims_band(past_claims),
        "AgeOfVehicle": vehicle_age_band(accident_date.year - vehicle_year),
        "AgeOfPolicyHolder": holder_age_band(holder_age),
        "BasePolicy": BASE_POLICY[policy_type],
        "VehicleCategory": vehicle_category,
        "VehiclePrice": vehicle_price_band(insured_value_inr),
        "Deductible": deductible_band(deductible_inr),
        "AccidentArea": accident_area,
        "Fault": fault,
        "PoliceReportFiled": yes_no(police_report_filed),
        "WitnessPresent": yes_no(witness_present),
        "AddressChange_Claim": address_change_band(address_changed_on, claim_date),
        "Month": MONTHS[accident_date.month - 1],
        "DayOfWeek": DAYS[accident_date.weekday()],
        "MonthClaimed": MONTHS[claim_date.month - 1],
        "DayOfWeekClaimed": DAYS[claim_date.weekday()],
    }


# Band features whose values have a natural order (used to pick the nearest
# known band if the training data lacks one, e.g. "1 to 7" days)
ORDERED_FEATURES = {
    "Days_Policy_Accident", "Days_Policy_Claim", "PastNumberOfClaims", "AgeOfVehicle",
    "AgeOfPolicyHolder", "VehiclePrice", "Deductible", "AddressChange_Claim",
}

# Every value our mapping functions can produce, per feature (in order for ORDERED_FEATURES).
# The training script checks these against the real dataset and warns about
# any value the model never saw (it would be ignored at prediction time).
APP_VALUES = {
    "Days_Policy_Accident": ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"],
    "Days_Policy_Claim": ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"],
    "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
    "AgeOfVehicle": ["new"] + [f"{y} years" for y in range(2, 8)] + ["more than 7"],
    "AgeOfPolicyHolder": ["16 to 17", "18 to 20", "21 to 25", "26 to 30", "31 to 35",
                          "36 to 40", "41 to 50", "51 to 65", "over 65"],
    "BasePolicy": list(BASE_POLICY.values()),
    "VehicleCategory": ["Sedan", "Sport", "Utility"],
    "VehiclePrice": ["less than 20000", "20000 to 29000", "30000 to 39000",
                     "40000 to 59000", "60000 to 69000", "more than 69000"],
    "Deductible": [300, 400, 500, 700],
    "AccidentArea": ["Urban", "Rural"],
    "Fault": ["Policy Holder", "Third Party"],
    "PoliceReportFiled": ["Yes", "No"],
    "WitnessPresent": ["Yes", "No"],
    "AddressChange_Claim": ["no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"],
    "Month": MONTHS,
    "DayOfWeek": DAYS,
    "MonthClaimed": MONTHS,
    "DayOfWeekClaimed": DAYS,
}
