# Rollback plan

Model versions live in `models/<version>/` (`model.joblib`, `metadata.json`, `reference.csv`).
`models/registry.json` says which one is served (`current`, `previous`, `history`). Every training run is also logged
to MLflow (`./mlruns`).

| Trigger (any one) | Threshold |
|---|---|
| Feature drift | PSI ≥ 0.25 on ≥ 2 features, or on the model score |
| Performance | AUC on matured loans drops by > 0.05 |
| Fairness | sex DP > 0.05 or age DP > 0.20 (lower 95 % CI bound) |
| Service | 5xx error rate > 1 % or `/health` reports `degraded` |

**Steps**
1. **Fast rollback, no rebuild (minutes):** restart the service pinned to the previous version:
   `docker run -e MODEL_VERSION=v1 -p 8000:8000 lod-api` (or `MODEL_VERSION=v1 uvicorn api.main:app`).
   Check `curl localhost:8000/health` → `"model_version":"v1"`.
2. **Permanent rollback:** `python scripts/rollback.py` (or `python scripts/rollback.py v1`), commit
   `models/registry.json`, push. CI re-runs lint → tests → Docker build + smoke test.
3. **Code rollback:** `git revert <commit>`; CI must pass before redeploying.
4. **Afterwards:** keep logging decisions, write an incident note, retrain on recent data, repeat the Stage 3 audit and
   promote a new version only after review.

**Economic shock.** If PSI fires because of a recession (amount, duration, employment, status), rolling back to an
older model does **not** help: both were trained on pre-shock data. The right action is to tighten review (raise the
threshold or route more cases to humans), collect matured labels and retrain. Rollback is for a bad *release*, not for
a changed *world*.
