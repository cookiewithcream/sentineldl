# SentinelDL - Sensitive Data Leakage Detection
#
#   make            full pipeline (data -> train -> evaluate -> detect -> demo)
#   make data       regenerate the corpus
#   make train      train the model
#   make eval       evaluate on the held-out test split
#   make detect     run detection on the sample document
#   make demo       build reports/demo.html
#   make test       numerical gradient check
#   make clean      delete generated data, models and reports

PY ?= python3

.PHONY: all data train eval detect demo test clean

all: data train eval detect demo

data:
	$(PY) generate_data.py

train:
	$(PY) train.py

eval:
	$(PY) evaluate.py

detect:
	$(PY) detect.py --file samples/sample_document.txt --json reports/sample_report.json

demo:
	$(PY) demo.py

test:
	$(PY) -m tests.test_gradients

clean:
	rm -f data/train.jsonl data/val.jsonl data/test.jsonl
	rm -f models/weights.npz models/meta.json models/checkpoint.npz
	rm -f reports/*.json reports/*.md reports/*.csv reports/*.html reports/*.txt
