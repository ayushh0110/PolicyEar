# PolicyEar. Run every target from this directory.
#
#   make venv       create .venv with the core, sandbox and dev dependencies (PyPI only)
#   make test       the package's own unit tests (tests/)
#   make lint       ruff and mypy over src and tests
#   make skeleton   a first end-to-end number on the small sandbox engines (minutes on 4 cores)
#   make venv-reference   .venv-reference with the pinned reference extra, minus spacy-curated-transformers (MEASURE.md)
#   make fetch-reference  install spaCy en_core_web_sm 3.7.1, download Kokoro-82M and faster-whisper *.en (network)
#   make measure    first measurement on the reference engines, offline: a small bench and timing (measure/day1/)
#   make measure-full  the full reference run (min(4, logical CPUs) workers; resumable); writes measure/bench.json
#   make table      print the tables of measure/bench.json again (policyear table --bench measure)
#   make measure-pack     measure-day1.zip: measure/day1 without the .wav files
#   The last three are `python -m policyear.measure --fetch | --run | --pack` with the .venv-reference interpreter,
#   which is how they run on Windows without make (MEASURE.md, Windows).
#   make reproduce  rescore the shipped transcripts (measure/runs) into build/reproduce, require every number to equal
#                   measure/bench.json, then check-readme; no model weights, no audio
#   make check-readme   every number in README.md against measure/bench.json and the sealed runs'
#                   measure-sealed/bench.json and measure-sealed-v2/bench.json (the v2 one is found beside measure/;
#                   exit 1 on any mismatch)

PYTHON ?= .venv/bin/python
POLICYEAR = PYTHONPATH=src $(PYTHON) -m policyear
REF_PYTHON ?= python3.12
REF = .venv-reference/bin/python
TORCH_INDEX ?=

.PHONY: venv venv-reference fetch-reference test lint skeleton measure measure-full measure-pack table reproduce \
	check-readme

venv:
	python3 -m venv .venv
	.venv/bin/pip install -e '.[sandbox,dev]'

test:
	$(PYTHON) -m pytest -q tests

lint:
	$(PYTHON) -m ruff check src tests examples
	$(PYTHON) -m mypy

skeleton:
	$(POLICYEAR) bench --backend sandbox --utts 40 --reruns 2 --channels clean16k,g711_loss2 --workers 4 --out build/skeleton

venv-reference:
	$(REF_PYTHON) -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else "kokoro needs Python 3.10 to 3.12: make venv-reference REF_PYTHON=python3.12")'
	$(REF_PYTHON) -m venv .venv-reference
	.venv-reference/bin/pip install --upgrade pip
	$(if $(TORCH_INDEX),.venv-reference/bin/pip install torch==2.16.0 --index-url $(TORCH_INDEX))
	.venv-reference/bin/pip install -e '.[reference,dev]'
	.venv-reference/bin/pip uninstall -y spacy-curated-transformers curated-transformers curated-tokenizers

fetch-reference:
	$(REF) -m policyear.measure --fetch

measure:
	$(REF) -m policyear.measure --run --out measure/day1

measure-full:
	$(REF) -m policyear.measure --full --out measure

table:
	$(POLICYEAR) table --bench measure

measure-pack:
	$(REF) -m policyear.measure --pack --out measure/day1

reproduce:
	@mkdir -p build/reproduce
	$(POLICYEAR) rescore --bench measure --out build/reproduce/bench.json --check > build/reproduce.log
	@tail -1 build/reproduce.log
	$(MAKE) check-readme

check-readme:
	$(POLICYEAR) check-readme --readme README.md --bench measure/bench.json --timing measure/day1/timing.json \
		--sealed measure-sealed/bench.json
