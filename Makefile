PY ?= python

.PHONY: all stage1 stage2 stage3 train drift notebooks test lint api report

all: stage1 stage2 stage3 train drift notebooks report   ## full reproduction (~15 min on 2 CPU cores)

stage1: ; $(PY) scripts/stage1_clustering.py
stage2: ; $(PY) scripts/stage2_generative.py
stage3: ; $(PY) scripts/stage3_fairness.py
train:  ; $(PY) scripts/train.py
drift:  ; $(PY) scripts/stage4_drift.py
notebooks: ; $(PY) scripts/build_notebooks.py && $(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
test: ; $(PY) -m pytest -q
lint: ; ruff check src api tests scripts
api:  ; uvicorn api.main:app --reload --port 8000
report:
	cd report && pandoc report.md -o report.pdf --pdf-engine=xelatex -V mainfont="DejaVu Serif" -V colorlinks
	pandoc MODEL_CARD.md -o report/model_card.pdf --pdf-engine=xelatex -V mainfont="DejaVu Serif" -V geometry:margin=1.1cm -V pagestyle=empty
