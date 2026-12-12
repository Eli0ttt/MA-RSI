# MA-RSI

MA-RSI searches for a multi-agent configuration that generates a publicly evaluated solver. Train tasks are `bbo`, `inventory`, `graph`, `game2048` and `cxr`. Test tasks are `iv` and `tdd`.

## Experiment settings

Install the Python requirements in `vendor/agent_engine/requirements.txt`. Public checks need Docker. Official hidden assessment uses Harbor.

```bash
cd /data/user/wenxinyi/experiments/MA-RSI
python -B -m core.cli.configure migrate
python -B -m core.cli.configure check
```

The migration preserves the existing BIGAI and OpenRouter keys, archives the old file privately in `./tmp`, and introduces provider catalogs. For a new installation, copy `env/experiment.env.example` to `env/experiment.env` and enter the keys locally. Normal CLI commands read that private file. Use `BIGAI_MODELS`, `USTC_MODELS`, and `OPENROUTER_MODELS` to register models. Enable registered models by listing them in `MODEL_POOL`. Names are case-sensitive. Qualify ambiguous names as `provider:model`. `META_MODEL` selects the decision and diagnostic model. `START_MODEL` supplies starting teams and newly added topology nodes.

The example sets `MODEL_REQUEST_TIMEOUT_SEC=600`, `MODEL_REQUEST_MAX_RETRIES=1`, and a 20-second connection timeout. Each HTTP attempt has a separate wall-clock limit within the remaining research budget. An initial request and one eligible retry give at most two HTTP requests per logical call. Automatic SDK retries are disabled. Transient network, timeout, rate-limit and server errors may be retried. Authentication and invalid-request errors are returned immediately. Worker logs contain provider, role, model, per-request elapsed time, input size and available usage metadata. Logs can distinguish a local deadline, connection error and an HTTP status. They cannot attribute unreported server queue time.

The selector validates structured actions against the legal menu. If a rejected decision reaches the search loop, the next request can ask the model for a single compiled topology or model option code. This decision is logged separately and does not assert a score direction. The runner can also fall back to a legal crossover, a registered prompt edit or a supported matched-slot model comparison. The Inventory public selfcheck budget is separate. It defaults to 300 seconds, reports progress at roughly 30-second intervals and cleans up the evaluation container on timeout.

## Topology mutations

The selector receives the complete parent MAS YAML, recent handoffs and run-local feedback. It chooses one topology action from the menu:

- Rewire. Change reporting edges among surviving nodes. An edit may remove nodes as part of reconnection. It may also replace edges without changing their count.
- Expand. Add one or more model-proposed nodes with a role and prompt and adjust the edges. Existing nodes stay in the graph.
- Shrink. Remove one or more existing nodes and reconnect survivors as required.

The runner assigns `START_MODEL` and the eight research tools to new nodes, leaves surviving bindings intact, and checks that the resulting configuration is a new valid DAG with one final solver producer. The registered writer remains the sole terminal. Existing node roles are preserved.

## Run one task per terminal

```bash
python -Bu -m core.cli.run check --task inventory &&
python -Bu -m core.cli.run start --task inventory --profile smoke
```

Smoke defaults to six valid distinct ASTs. Run any other task in its own terminal. Qualify again after settings or code changes. Formal defaults to eight valid distinct ASTs.

```bash
python -Bu -m core.cli.run check --task inventory --profile formal &&
python -Bu -m core.cli.run start --task inventory --profile formal --num 1
```

This writes `outputs/train/01/inventory`. Within a numbered batch, tasks have separate directories and share
`batch_summary.json`, `results.csv` and the `hidden/` receipt directory. Test with `--memory` uses
`outputs/test_wi/<num>/<task>`. Test without `--memory` uses `outputs/test_wo/<num>/<task>`.
Smoke adds a `smoke/` subdirectory inside the numbered batch. Task logs are under `tmp/logs/<group>/<num>/<task>.log` for formal runs. Structured receipts and research traces remain in the output batch.
Separate tasks can run concurrently. The filesystem uses directory guards for duplicate launches and shared indexes.

To move legacy outputs, stop all workers and hidden grading, preview the plan, then apply it:

```bash
python -B -m core.cli.migrate_outputs
python -B -m core.cli.migrate_outputs --apply
```

Legacy indexes and lock files are archived to `tmp/legacy-output-indexes`. Individual run receipts are preserved.
For a saved run that stopped on selector validation, check whether the selector can now return a legal decision
without creating another attempt:

```bash
python -Bu -m core.cli.selector_check outputs/train/02/inventory
```

Run several independent tasks from one terminal:

```bash
python -Bu -m core.cli.batch --num 4 bbo cxr
```

The process returns a nonzero status when any selected task fails qualification or ends without a frozen public selection.

## Reusing Train experience

```bash
python -Bu -m core.cli.memory --profile formal --batch outputs/train --out meta/train-formal.json
python -Bu -m core.cli.run check --split test --task iv --profile formal &&
python -Bu -m core.cli.run start --split test --task iv --profile formal \
  --memory meta/train-formal.json
```

The optional snapshot uses Train evidence only. It binds its source profile and revision. Test reads a frozen copy. For scores from the official hidden evaluator:

```bash
python -Bu -m core.evaluation.hidden --split train --task inventory --num 1 --run
python -Bu -m core.evaluation.hidden --split test --task iv --num 1 --with-memory --run
```

Omit `--run` to preview eligible submissions. The hidden agent stages the hash-verified formal winner. Set `HARBOR_BIN` in the private environment for a local executable. `RSI_SEALED_TASKS_ROOT` is an optional local directory containing the official pinned RSI-Exam task bundles for hidden grading. The directory directly contains each official task directory with its `task.toml`, `environment/` and `tests/`. The evaluator downloads the pinned bundles to `tmp/official/<revision>/` if the variable is empty. Public smoke and formal search do not use this directory.
