# MA-RSI

MA-RSI searches for a multi-agent configuration that generates a publicly evaluated solver. Train tasks are `bbo`, `inventory`, `graph`, `game2048` and `cxr`. Test tasks are `iv` and `tdd`.

## Experiment settings

Install the Python requirements in `vendor/agent_engine/requirements.txt`. Public checks need Docker. Official hidden assessment uses Harbor.

```bash
cd /data/user/wenxinyi/experiments/MA-RSI
python -B -m core.cli.configure check
```

For a new installation, copy `env/experiment.env.example` to `env/experiment.env` and enter the keys locally. Normal CLI commands read that private file. Use `BIGAI_MODELS`, `USTC_MODELS`, and `OPENROUTER_MODELS` to register models. Enable registered models by listing them in `MODEL_POOL`. Names are case-sensitive. Qualify ambiguous names as `provider:model`. `META_MODEL` selects the decision and diagnostic model. `START_MODEL` and `MAS_PARTNER_MODEL` supply the single three-level parallel_proposals seed. Each expansion selects its own active model using node evidence.

The example sets `MODEL_REQUEST_TIMEOUT_SEC=600`, `MODEL_REQUEST_MAX_RETRIES=1`, and a 20-second connection timeout. Each HTTP attempt has a separate wall-clock limit within the remaining research budget. An initial request and one eligible retry give at most two HTTP requests per logical call. Automatic SDK retries are disabled. Transient network, timeout, rate-limit and server errors may be retried. Authentication and invalid-request errors are returned immediately. Worker logs contain provider, role, model, per-request elapsed time, input size and available usage metadata. Logs can distinguish a local deadline, connection error and an HTTP status. They cannot attribute unreported server queue time.

The default ARB_OUTPUT_TOKEN_LIMIT is 500000 per task across generation, decisions and diagnostics. Each physical request reserves its maximum, then settles against reported completion tokens. Missing usage and failed requests consume their reservation. Runtime probes are writer-only. The Graph contract uses a colorable synthetic cycle for interface checks. Only the official public selfcheck determines the score.

Each derived trial starts with a solver experiment and an independent review of the MAS. The reviewer uses literal action keys, evidence references and process tests. It compares an edit with keeping the DAG, including a tradeoff for either choice. A rejected review reuses the experiment and is never silently turned into keep. Reserved exploration trials allow cold-start model comparisons. Other model edits require matched support or observed friction. MA_RSI_CONTEXT_CHARS is a soft agent input bound. SELECTOR_FALLBACK_MODEL optionally provides a second transport route.

Agents can search the instruction, starter or private candidate by literal text with research_find. Use research_edit_candidate to replace a unique exact span, or research_write_candidate to replace the file. research_diff compares the current draft to the registered parent or starter. The isolated public runtime probe remains bounded.

## Topology mutations

The selector receives the complete parent MAS YAML, recent handoffs and run-local feedback. It chooses one topology action from the menu:

- Rewire. Change reporting edges among surviving nodes. An edit may remove nodes as part of reconnection. It may also replace edges without changing their count.
- Expand. Add one or more model-proposed nodes with a role and prompt and adjust the edges. Existing nodes stay in the graph.
- Shrink. Remove one or more existing nodes and reconnect survivors as required.

Each new node requires id, role, prompt, model_id, evidence_id and model_reason. The runner validates the model and node reference, supplies all eleven tools, leaves surviving bindings intact, and checks that the resulting configuration is a new valid DAG with one final solver producer. The registered writer remains the sole terminal. Existing node roles are preserved.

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

## Evidence and storage

The event ledger records plans, decisions, results and diagnoses. Each attempt retains the evaluated candidate, configuration, official output, result, node reports, audited tools, access index and distinct written drafts. The working experiment and bounded summary are temporary. Recover its proposal from the proposed event and its prior memory using core.experience.rolling.replay(run, history_through). A zero boundary means no prior summary. run_memory.json is a run-local projection. final/ holds frozen deliverables and recheck output. Partial results never qualify for transfer.

Run several independent tasks from one terminal:

```bash
python -Bu -m core.cli.batch --num 4 bbo cxr
```

The process returns a nonzero status when any selected task fails qualification or ends without a frozen public selection.

## Reusing Train experience

```bash
python -Bu -m core.cli.memory --profile formal --batch outputs/train --out outputs/train/07/experience.json
python -Bu -m core.cli.run check --split test --task iv --profile formal &&
python -Bu -m core.cli.run start --split test --task iv --profile formal \
  --memory outputs/train/07/experience.json
```

Build an experience snapshot only after at least two distinct Train tasks freeze. Schema v2 stores task-independent skills and SHA-256 references to configs/mas/learned/*.yaml. Rebuild v1 snapshots from verified evidence. Preserve the referenced YAML files alongside the project. Test freezes the skill input and any selected template locally. It binds its source profile and revision. Test reads a frozen copy. For scores from the official hidden evaluator:

```bash
python -Bu -m core.evaluation.hidden --split train --task inventory --num 1 --run
python -Bu -m core.evaluation.hidden --split test --task iv --num 1 --with-memory --run
```

Omit `--run` to preview eligible submissions. The hidden agent stages the hash-verified formal winner. Set `HARBOR_BIN` in the private environment for a local executable. `RSI_SEALED_TASKS_ROOT` is an optional local directory containing the official pinned RSI-Exam task bundles for hidden grading. The directory directly contains each official task directory with its `task.toml`, `environment/` and `tests/`. The evaluator downloads the pinned bundles to `tmp/official/<revision>/` if the variable is empty. Public smoke and formal search do not use this directory.
