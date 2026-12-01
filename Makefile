.DEFAULT_GOAL := help

UV ?= $(if $(wildcard .cache/setup-tools/bin/uv),.cache/setup-tools/bin/uv,uv)
export UV_CACHE_DIR ?= $(CURDIR)/.cache/uv
export UV_PYTHON_INSTALL_DIR ?= $(CURDIR)/.cache/python
EXPERIMENT ?= experiments/unityhpc-starter-experiment/job.yaml
EXPERIMENT_DIR := $(patsubst %/,%,$(dir $(EXPERIMENT)))
RUN_ID ?=
WALLTIME_SECONDS ?=
RUNNER ?= unityhpc
RUNNER_CONFIG ?=
VARIANT ?=
SHARD ?=
NO_UNPACK ?=
TASK_LIST ?=

SELECTION_ARGS = $(if $(VARIANT),--variant "$(VARIANT)") $(if $(SHARD),--shard "$(SHARD)") $(if $(TASK_LIST),--task-list "$(TASK_LIST)")
UNPACK_ARG = $(if $(filter 1,$(NO_UNPACK)),--no-unpack)
RUNNER_ARGS = --runner "$(RUNNER)" $(if $(RUNNER_CONFIG),--runner-config "$(RUNNER_CONFIG)")

EVAL = $(UV) run --locked agentic-eval

.PHONY: help setup check validate run require-run submit status fetch evaluate collect backup

help:
	@printf '%s\n' \
	  'make setup                       Install locked dependencies, including Harbor' \
	  'make check                       Run tests and lint checks' \
	  'make validate                    Check EXPERIMENT and its Harbor tasks' \
	  'make run RUN_ID=<id>             Run EXPERIMENT locally with harbor run' \
	  'make submit RUN_ID=<id>          Submit EXPERIMENT to RUNNER (Unity by default)' \
	  'make status RUN_ID=<id>          Read Unity status' \
	  'make fetch RUN_ID=<id>           Download the run into the experiment output' \
	  'make evaluate RUN_ID=<id>        Submit, wait, fetch, and verify a Unity run' \
	  'make collect RUN_ID=<id>         Resume collection for an existing Unity run' \
	  'make backup [RUN_ID=<id>]        Copy finished runs and assets to Drive and verify' \
	  'Starter rerun: make evaluate RUN_ID=<new-id> RUNNER_CONFIG=src/runners/unityhpc/connections/short.yaml WALLTIME_SECONDS=10800' \
	  '' \
	  'Set EXPERIMENT to another job.yaml. Set a new RUN_ID for each submission.' \
	  'Set RUNNER_CONFIG to select a Unity connection.' \
	  'Set NO_UNPACK=1 with fetch or collect to keep the fetched archive.' \
	  'Modal: RUNNER=modal EXPERIMENT=experiments/modal-starter-experiment/job.yaml (run modal token new once).' \
	  'Unity setup: copy src/runners/unityhpc/connections/local.example.yaml to local.yaml and set your values.'

setup:
	./scripts/setup.sh

check:
	$(UV) run --locked pytest
	$(UV) run --locked ruff check .
	$(UV) run --locked ruff format --check .

validate:
	$(EVAL) validate "$(EXPERIMENT)" $(SELECTION_ARGS)

run: require-run
	$(EVAL) run "$(EXPERIMENT)" --run-id "$(RUN_ID)" $(SELECTION_ARGS)

require-run:
	@test -n "$(RUN_ID)" || { printf '%s\n' 'Set RUN_ID to a new run identity, for example RUN_ID=starter-001.' >&2; exit 2; }

submit: require-run
	$(EVAL) submit "$(EXPERIMENT)" --run-id "$(RUN_ID)" $(RUNNER_ARGS) $(SELECTION_ARGS) $(if $(WALLTIME_SECONDS),--walltime-seconds "$(WALLTIME_SECONDS)")

status: require-run
	$(EVAL) status --run-id "$(RUN_ID)" $(RUNNER_ARGS)

fetch: require-run
	$(EVAL) fetch $(UNPACK_ARG) --run-id "$(RUN_ID)" $(RUNNER_ARGS) $(SELECTION_ARGS) --output "$(EXPERIMENT_DIR)/output/$(RUN_ID)"

evaluate: require-run
	./scripts/run_unity_eval.sh "$(EXPERIMENT)" --run-id "$(RUN_ID)" $(RUNNER_ARGS) $(SELECTION_ARGS) $(if $(WALLTIME_SECONDS),--walltime-seconds "$(WALLTIME_SECONDS)")

collect: require-run
	./scripts/collect_unity_eval.sh "$(EXPERIMENT)" $(UNPACK_ARG) --run-id "$(RUN_ID)" $(RUNNER_ARGS) $(SELECTION_ARGS)

backup:
	$(UV) run --locked python -m runners.unityhpc.backup backup "$(EXPERIMENT_DIR)" $(if $(RUN_ID),--run-id "$(RUN_ID)")
