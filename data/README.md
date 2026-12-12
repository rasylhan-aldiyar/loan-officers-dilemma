# Data

`raw/german_credit.csv` — Statlog (German Credit Data), 1,000 loan applicants, 20 attributes,
target `credit_risk` (1 = good, 0 = bad; 700/300). Public and anonymised (Hofmann, 1994;
UCI Machine Learning Repository). The file is a labelled CSV mirror:
<https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv>.

## Label corrections applied in `src/lod/data.py`
* `purpose`: labels in the mirror are shifted by one position for codes A42–A410. They were
  restored to the Statlog documentation by matching category counts (e.g. A43 radio/television, n = 280).
* `status`: the A11 level (n = 274) is relabelled `... < 0 DM`.

## Known problem with the protected attribute
Groemping (2019) showed that the Statlog code table contains severe errors and published the
corrected *South German Credit* data. According to the corrected documentation the code we read
as "female : divorced/separated/married" (A92) also contains **male singles**, so sex cannot be
recovered exactly. We follow the fairness literature (e.g. AIF360) and use A92 as "female",
but treat it as a **noisy proxy label** and report results for `age_group` (<25 vs ≥25) as well.
Interpretations that rely on category labels (cluster profiles) should be read with this in mind.
