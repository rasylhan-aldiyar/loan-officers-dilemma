"""Roll the served model back to the previous registered version.
Usage: python scripts/rollback.py            -> current := previous
       python scripts/rollback.py v1         -> current := v1
Then restart the API (or redeploy the container); /health reports the active version."""
import json
import sys
from pathlib import Path

REG = Path(__file__).resolve().parents[1] / "models" / "registry.json"
reg = json.load(open(REG))
target = sys.argv[1] if len(sys.argv) > 1 else reg["previous"]
if not (REG.parent / target / "model.joblib").exists():
    sys.exit(f"version {target} not found in models/")
reg["previous"], reg["current"] = reg["current"], target
json.dump(reg, open(REG, "w"), indent=2)
print(f"current model -> {target} (previous: {reg['previous']})")
