# Working in GitHub Codespaces (no local Docker needed)

Everything below runs in the browser. Codespaces gives you a Linux VM with this repository, Python 3.13 and Docker
(through the `docker-in-docker` feature in `.devcontainer/devcontainer.json`).

> Status: the devcontainer configuration is written but **has not been tested in a real Codespace yet**.
> The author must run steps 1–6 once and confirm.

## 1. Create the repository and open a Codespace
1. Push this folder to GitHub (see section 7) or create the repo first and upload.
2. On the repository page: **Code → Codespaces → Create codespace on main**.
3. Wait 3–6 minutes. `postCreateCommand` installs CPU-only PyTorch and `requirements.txt` automatically.

## 2. Check the environment
```bash
python --version          # 3.13.x
python -m pytest -q       # 17 passed
docker --version          # Docker works if this prints a version
```
If `docker` is missing: **Ctrl+Shift+P → Codespaces: Rebuild Container**. If it still fails, Docker is not available
in your Codespace; test the API with uvicorn (step 4). The Dockerfile is then built in CI (GitHub Actions job `build`).

## 3. Reproduce the experiments
```bash
make all      # or one by one:
python scripts/stage1_clustering.py
python scripts/stage2_generative.py     # ~10 min
python scripts/stage3_fairness.py
python scripts/train.py
python scripts/stage4_drift.py
```

## 4. Run the API without Docker
```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Codespaces shows a pop-up "Port 8000 is available" → **Open in Browser**, then add `/docs` to the URL.
Or open the **Ports** tab and click the globe icon next to 8000.

## 5. Build and run the Docker image
```bash
docker build -t lod-api .
docker run -d --name lod -p 8000:8000 lod-api
curl localhost:8000/health
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d @tests/example_applicant.json
docker logs lod             # see request logs
docker stop lod && docker rm lod
```
Rebuild after changes: `docker build -t lod-api .` again (only changed layers are rebuilt).
Rollback test: `docker run -d -p 8000:8000 -e MODEL_VERSION=v1 lod-api`.

## 6. Test the endpoints
* Browser: `https://<codespace>-8000.app.github.dev/docs` → **Try it out**.
* Validation: send `{"sex": "female", ...}` → **422**.

## 7. Commit and push
```bash
git add -A
git commit -m "Stage 1: segmentation and null-model check"
git push
```
Then check the **Actions** tab: lint → test → build must be green.

**Costs:** free personal accounts include a monthly Codespaces quota. Stop the Codespace when you finish
(**Codespaces → … → Stop**).
