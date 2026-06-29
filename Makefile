PYTHON ?= python3
PYTHONPATH := $(CURDIR)/src
RESULTS ?= artifacts
DATA_DIR ?= data/generated
POSTMORTEMS ?= data/private/postmortems.yaml
BENIGN_REFERENCE ?= data/private/benign_reference.json
NEGATIVE_SOURCE ?= data/private/negative_candidates.parquet
ANOMALY_COUNT ?= 37418
MAX_NODES ?= 0
EPOCHS ?= 50
SEEDS ?= 5

.PHONY: install verify validate-provenance data split bench-main bench-ablation bench-transfer bench-percat bench-adversarial bench-infonce bench-all aggregate-main aggregate-adversarial alpha compile clean

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

compile:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m compileall -q src

verify:
	PYTHONPATH=$(PYTHONPATH) PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/contract_check.py

validate-provenance:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.validate_provenance \
		--input $(POSTMORTEMS) \
		--min-incidents 78 \
		--min-categories 12 \
		--out-report $(RESULTS)/provenance_report.json

data: validate-provenance
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.data.build_anomaly_corpus \
		--postmortem-sources $(POSTMORTEMS) \
		--two-source-required \
		--out $(DATA_DIR)/anomaly/corpus.parquet
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.split_temporal \
		--input $(DATA_DIR)/anomaly/corpus.parquet \
		--out-dir $(DATA_DIR)/anomaly
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.synth.gen_benign \
		--num-trajectories 18200 \
		--hop-distribution $(BENIGN_REFERENCE) \
		--wasserstein-validate $(BENIGN_REFERENCE) \
		--out $(DATA_DIR)/benign_synth/trajectories.parquet
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.data.build_negative_pool \
		--source-parquet $(NEGATIVE_SOURCE) \
		--anomaly-count $(ANOMALY_COUNT) \
		--target-ratio 10000 \
		--temporal-window 2025-01-01:2026-02-28 \
		--out $(DATA_DIR)/negative/pool_test.parquet

split:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.split_temporal \
		--input $(DATA_DIR)/anomaly/corpus.parquet \
		--out-dir $(DATA_DIR)/anomaly

bench-main:
	mkdir -p $(RESULTS)/main
	@for seed in $$(seq 1 $(SEEDS)); do \
		PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.bench_main \
			--seed $$seed \
			--epochs $(EPOCHS) \
			--max-nodes $(MAX_NODES) \
			--train $(DATA_DIR)/anomaly/train.parquet \
			--val $(DATA_DIR)/anomaly/val.parquet \
			--test $(DATA_DIR)/anomaly/test.parquet \
			--benign $(DATA_DIR)/benign_synth/trajectories.parquet \
			--negpool $(DATA_DIR)/negative/pool_test.parquet \
			--out $(RESULTS)/main/seed_$$seed.json; \
	done

bench-ablation:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.bench_ablation \
		--seeds $(SEEDS) --epochs $(EPOCHS) --max-nodes $(MAX_NODES) \
		--train $(DATA_DIR)/anomaly/train.parquet \
		--val $(DATA_DIR)/anomaly/val.parquet \
		--test $(DATA_DIR)/anomaly/test.parquet \
		--benign $(DATA_DIR)/benign_synth/trajectories.parquet \
		--negpool $(DATA_DIR)/negative/pool_test.parquet \
		--out $(RESULTS)/ablation.csv

bench-transfer:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.bench_transfer \
		--seeds $(SEEDS) --epochs $(EPOCHS) --max-nodes $(MAX_NODES) \
		--source eth_bsc --targets polygon_arb,avax_bsc,evm_solana \
		--train $(DATA_DIR)/anomaly/train.parquet \
		--val $(DATA_DIR)/anomaly/val.parquet \
		--test $(DATA_DIR)/anomaly/test.parquet \
		--benign $(DATA_DIR)/benign_synth/trajectories.parquet \
		--negpool $(DATA_DIR)/negative/pool_test.parquet \
		--out $(RESULTS)/transfer.csv

bench-percat:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.bench_percat \
		--seeds $(SEEDS) --epochs $(EPOCHS) --max-nodes $(MAX_NODES) \
		--train $(DATA_DIR)/anomaly/train.parquet \
		--val $(DATA_DIR)/anomaly/val.parquet \
		--test $(DATA_DIR)/anomaly/test.parquet \
		--benign $(DATA_DIR)/benign_synth/trajectories.parquet \
		--negpool $(DATA_DIR)/negative/pool_test.parquet \
		--out $(RESULTS)/per_category.csv

bench-adversarial:
	mkdir -p $(RESULTS)/adversarial
	@for strategy in rapid intent mixer poisoning combined; do \
		PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.bench_adversarial \
			--strategy $$strategy --seeds $(SEEDS) --epochs $(EPOCHS) --max-nodes $(MAX_NODES) \
			--train $(DATA_DIR)/anomaly/train.parquet \
			--val $(DATA_DIR)/anomaly/val.parquet \
			--test $(DATA_DIR)/anomaly/test.parquet \
			--benign $(DATA_DIR)/benign_synth/trajectories.parquet \
			--negpool $(DATA_DIR)/negative/pool_test.parquet \
			--out $(RESULTS)/adversarial/$$strategy.json; \
	done

bench-infonce:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.bench_infonce_validate \
		--seed 42 --epochs $(EPOCHS) --max-nodes $(MAX_NODES) \
		--train $(DATA_DIR)/anomaly/train.parquet \
		--val $(DATA_DIR)/anomaly/val.parquet \
		--test $(DATA_DIR)/anomaly/test.parquet \
		--benign $(DATA_DIR)/benign_synth/trajectories.parquet \
		--negpool $(DATA_DIR)/negative/pool_test.parquet \
		--out $(RESULTS)/infonce_validate.json

aggregate-main:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.aggregate_main \
		$(RESULTS)/main/seed_*.json --out $(RESULTS)/main_aggregated.csv

aggregate-adversarial:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.aggregate_adv \
		$(RESULTS)/adversarial/*.json --out $(RESULTS)/adversarial_aggregated.csv

alpha:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m bridgegraph.scripts.autotune_alpha \
		--epochs $(EPOCHS) --max-nodes $(MAX_NODES) \
		--train $(DATA_DIR)/anomaly/train.parquet \
		--val $(DATA_DIR)/anomaly/val.parquet \
		--test $(DATA_DIR)/anomaly/test.parquet \
		--benign $(DATA_DIR)/benign_synth/trajectories.parquet \
		--negpool $(DATA_DIR)/negative/pool_test.parquet \
		--out $(RESULTS)/alpha.txt

bench-all: bench-main aggregate-main bench-ablation bench-transfer bench-percat bench-adversarial aggregate-adversarial bench-infonce alpha

clean:
	rm -rf artifacts data/generated build dist *.egg-info src/*.egg-info
