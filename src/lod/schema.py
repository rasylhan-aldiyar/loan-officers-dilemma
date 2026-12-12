"""Pydantic request/response schemas for the scoring API.
There is deliberately no sex / personal_status field: the model never receives it."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["... < 0 DM", "0 <= ... < 200 DM", "... >= 200 DM / salary for at least 1 year",
                 "no checking account"]
CreditHistory = Literal["no credits taken/all credits paid back duly", "all credits at this bank paid back duly",
                        "existing credits paid back duly till now", "delay in paying off in the past",
                        "critical account/other credits existing"]
Purpose = Literal["car (new)", "car (used)", "furniture/equipment", "radio/television", "domestic appliances",
                  "repairs", "education", "retraining", "business", "others"]
Savings = Literal["... < 100 DM", "100 <= ... < 500 DM", "500 <= ... < 1000 DM", "... >= 1000 DM",
                  "unknown/no savings account"]
Employment = Literal["unemployed", "... < 1 year", "1 <= ... < 4 years", "4 <= ... < 7 years", "... >= 7 years"]
OtherDebtors = Literal["none", "co-applicant", "guarantor"]
Property = Literal["real estate", "building society savings agreement/life insurance", "car or other",
                   "unknown/no property"]
OtherPlans = Literal["bank", "stores", "none"]
Housing = Literal["rent", "own", "for free"]
Job = Literal["unemployed/unskilled - non-resident", "unskilled - resident", "skilled employee/official",
              "management/self-employed/highly qualified employee/officer"]
YesNo = Literal["yes", "no"]


class Applicant(BaseModel):
    model_config = ConfigDict(extra="forbid")   # unknown fields (e.g. "sex") are rejected with 422

    status: Status
    duration: int = Field(..., ge=1, le=120, description="credit duration in months")
    credit_history: CreditHistory
    purpose: Purpose
    amount: int = Field(..., ge=100, le=100_000, description="credit amount in DM")
    savings: Savings
    employment_duration: Employment
    installment_rate: int = Field(..., ge=1, le=4)
    other_debtors: OtherDebtors
    present_residence: int = Field(..., ge=1, le=4)
    property: Property
    age: int = Field(..., ge=18, le=100)
    other_installment_plans: OtherPlans
    housing: Housing
    number_credits: int = Field(..., ge=1, le=10)
    job: Job
    people_liable: int = Field(..., ge=1, le=10)
    telephone: YesNo
    foreign_worker: YesNo


class Prediction(BaseModel):
    probability_good: float
    decision: Literal["approve", "refer_to_human_review"]
    threshold: float
    segment: int
    segment_name: str
    model_version: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_version: str | None
    model_loaded: bool


EXAMPLE = {
    "status": "no checking account", "duration": 12, "credit_history": "existing credits paid back duly till now",
    "purpose": "radio/television", "amount": 2000, "savings": "... < 100 DM",
    "employment_duration": "1 <= ... < 4 years", "installment_rate": 2, "other_debtors": "none",
    "present_residence": 2, "property": "car or other", "age": 30, "other_installment_plans": "none",
    "housing": "own", "number_credits": 1, "job": "skilled employee/official", "people_liable": 1,
    "telephone": "no", "foreign_worker": "yes",
}
