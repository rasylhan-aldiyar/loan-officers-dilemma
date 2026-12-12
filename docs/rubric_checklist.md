# Rubric checklist (RK2, variant 5)

| Stage | Requirement | Status | Where |
|---|---|---|---|
| 1 | EDA (missing, duplicates, distributions, correlation) | ✅ | `stage1.json: data_quality, correlation`; `figures/stage1_eda.png`, `stage1_correlation.png` |
| 1 | ≥ 2 clustering methods | ✅ k-means, Ward, GMM | `src/lod/clustering.py` |
| 1 | ≥ 2 dimensionality reductions | ✅ PCA, t-SNE (perplexity 5, 30) | `figures/stage1_projections.png` |
| 1 | k by ≥ 3 criteria | ✅ silhouette, CH, DB, BIC, bootstrap ARI | `figures/stage1_k_selection.png` |
| 1 | 20-bootstrap ARI stability | ✅ | `stage1.json: stability_ari` |
| 1 | plain-language profile per cluster | ✅ 4 named segments | `results/stage1_profiles.csv`, report §2 |
| 1 | null-model trap | ✅ column permutation + single Gaussian | `figures/stage1_null_model.png` |
| 2 | VAE + GAN | ✅ CVAE, conditional WGAN-GP | `src/lod/generative.py` |
| 2 | latent plot + interpolation | ✅ | `figures/stage2_latent.png`, `stage2_interpolation.png` |
| 2 | β sweep | ✅ 6 values × 5 seeds | `figures/stage2_beta_sweep.png` |
| 2 | concrete mode-collapse test | ✅ category coverage + NDB cells + distinct ratio | `stage2.json: quality` |
| 2 | quantitative quality metric | ✅ C2ST AUC | same |
| 2 | train synthetic / test real | ✅ TSTR | `stage2.json: tstr` |
| 2 | nearest-neighbour privacy | ✅ DCR + exact copies | same |
| 2 | compare with SMOTE | ✅ + random oversampling, 5 splits, paired Δ | `figures/stage2_oversampling.png` |
| 3 | ≥ 2 fairness metrics + 95 % bootstrap CI | ✅ DP, DI, EO; 1,000 resamples | `stage3.json` |
| 3 | intersectional subgroup | ✅ sex × age | same |
| 3 | proxy feature | ✅ age (AUC 0.64); all features 0.71 | `figures/stage3_proxies.png` |
| 3 | mitigation + trade-off curve | ✅ reweighing + group thresholds | `figures/stage3_tradeoff.png` |
| 3 | one-page Model Card | ✅ | `MODEL_CARD.md`, `report/model_card.pdf` |
| 4 | FastAPI /predict /health + Pydantic | ✅ | `api/main.py`, `src/lod/schema.py` |
| 4 | Dockerfile | ✅ built and smoke-tested in GitHub Actions (job `build`) | `Dockerfile` |
| 4 | ≥ 5 pytest tests | ✅ 17 | `tests/` |
| 4 | GitHub Actions lint/test/build | ✅ green run on GitHub (lint → test → build) | `.github/workflows/ci.yml` |
| 4 | MLflow | ✅ | `scripts/train.py`, `./mlruns` |
| 4 | drift with PSI + KS | ✅ shock + concept-only | `figures/stage4_drift.png` |
| 4 | rollback plan in README | ✅ | `README.md`, `docs/rollback_plan.md` |
| 5 | case study tied to results | ✅ Apple Card | report §7, `docs/apple_card_case.md` |
| 5 | essay "My project in 2030" | ✅ fact vs prediction | report §8, `docs/future_2030.md` |
| all | seeds fixed, mean ± sd over ≥ 5 runs | ✅ | `src/lod/config.py` |
| all | AI use disclosed | ✅ | README, report |

**Still to be done by the author:** own commits in the Git history (the first commits were pushed by Claude, marked
`via Claude`); checking the Codespaces setup once; the 2-minute demo video; rehearsing the viva (`docs/defense_ru_en.md`).
Optional bonus (+5): public deployment (for example Hugging Face Spaces).
