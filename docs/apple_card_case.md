# Stage 5 case study — the Apple Card credit-limit controversy (2019–2021)

*One page. Facts are sourced; my interpretation is marked as such.*

## What happened (documented facts)
* **Nov 2019.** Software developer David Heinemeier Hansson posted on social media that the Apple Card (issued by
  Goldman Sachs, launched 2019) gave him a credit limit about 20 times higher than his wife's, although they filed joint
  tax returns. Others, including Apple co-founder Steve Wozniak, reported similar experiences. Hansson summed up the
  complaint: *not a gender-discrimination intent, but a gender-discrimination outcome* from a "black box".
* The New York State Department of Financial Services (NYDFS) opened a fair-lending investigation.
* **23 March 2021.** NYDFS reported that its review — thousands of pages of records, interviews with applicants and
  witnesses, and underwriting data for about **400,000** New York applicants — found **no evidence of unlawful
  discrimination** (neither disparate treatment nor disparate impact) under fair-lending law. The bank had a fair-lending
  programme designed to keep prohibited characteristics out of the model. Spouses who share accounts may still have
  different credit profiles (for example, an authorised user builds little credit history of their own), and lenders may
  consider them separately.
* NYDFS also said that credit scoring and anti-discrimination rules need strengthening and modernising. Goldman and
  Apple improved transparency, started a programme to help declined applicants, and dropped a rule that made approved
  customers wait six months before appealing their terms.

## Fairness concerns
1. **Fairness through unawareness.** "The model does not use gender" was the defence. My project tests exactly this
   claim (see below).
2. **Proxy discrimination.** Credit history, income type or account ownership can carry gender information. The
   authorised-user effect is a structural disadvantage: it is legal, but it falls more on one sex in practice.
3. **Opacity and process.** Customers got no reasons and had no fast appeal. The harm came as much from the missing
   explanation as from the number itself.

## Limits of the public evidence
* The viral evidence was **n ≈ 2 anecdotal couples**. That cannot show a group-level disparity.
* The model, features and data are **not public**. Outsiders cannot reproduce the NYDFS analysis or compute
  demographic parity or equalized odds with confidence intervals.
* "No **unlawful** discrimination" is a legal finding under the law as it stood. It is not the same as "every
  fairness metric is zero"; the report itself asks for the law to be modernised.
* The NYDFS covered New York applicants only.

## Connection to my results (interpretation)
* In German Credit, the 19 non-sex features predict the sex code with **AUC 0.71**. Removing the column halves the
  approval gap (8.8 → 4.8 ± 1.1 pp) but does not remove it. "We don't use gender" is therefore **not** a fairness
  guarantee.
* But the remaining gap is small, its 95 % CI nearly touches 0, and it travels through **legitimate-looking credit
  variables** (age, employment duration, housing). That is very close to the NYDFS finding that credit factors
  explained the differences. Both stories can be true at once.
* My largest disparity is by **age** (DP 0.16) and for **young applicants of both sexes** (equalized-odds gap 0.22).
  An audit that only checks sex would miss it.

## What a responsible credit-scoring system should do
Measure group outcomes (DP, EO, TPR/FPR) **with uncertainty**, including intersectional groups. Search for proxies.
Mitigate without using sex at decision time (my choice: reweighing). Give every applicant **reasons and a
counterfactual** ("with a duration under 24 months you would be approved"). Offer a human appeal with no waiting
period. Monitor drift and fairness after deployment. Publish a Model Card.

**Sources:** NYDFS, *Report on Apple Card Investigation*, March 2021
(dfs.ny.gov/system/files/documents/2021/03/rpt_202103_apple_card_investigation.pdf); TechCrunch, AppleInsider,
Reuters and Banking Dive coverage of 23 March 2021.
