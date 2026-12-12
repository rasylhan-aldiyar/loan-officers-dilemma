from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw" / "german_credit.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

SEEDS = [0, 1, 2, 3, 4]          # every randomness-dependent result is run on these 5 seeds
GLOBAL_SEED = 42
N_BOOT = 1000                    # bootstrap resamples for 95% CIs
N_BOOT_STABILITY = 20            # bootstrap samples for clustering stability (ARI)

TARGET = "credit_risk"           # 1 = good credit, 0 = bad credit
NUMERIC = ["duration", "amount", "installment_rate", "present_residence",
           "age", "number_credits", "people_liable"]
CATEGORICAL = ["status", "credit_history", "purpose", "savings", "employment_duration",
               "other_debtors", "property", "other_installment_plans", "housing", "job",
               "telephone", "foreign_worker"]
# personal_status_sex is NOT a model feature: it is the source of the protected attribute.
PROTECTED_SOURCE = "personal_status_sex"
FEATURES = NUMERIC + CATEGORICAL

for p in (RESULTS, FIGURES, MODELS):
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only or non-root container: the API only reads models/
        pass
