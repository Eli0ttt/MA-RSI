#!/usr/bin/env bash
set -euo pipefail
# 初始化 Conda 并激活 mem 环境
source /data/user/wenxinyi/miniconda3/etc/profile.d/conda.sh
conda activate /data/user/wenxinyi/miniconda3/envs/mem
# 确认当前 Python 环境
echo "[ENV] CONDA_PREFIX=$CONDA_PREFIX"
echo "[ENV] Python=$(command -v python)"
if [[ "${1:-}" == --probe-bbo || "${1:-}" == --search-bbo || "${1:-}" == --train-bbo || "${1:-}" == --search-inventory || "${1:-}" == --train-inventory || "${1:-}" == --search-graph || "${1:-}" == --train-graph || "${1:-}" == --search-dcf || "${1:-}" == --train-dcf || "${1:-}" == --probe-iv ]]; then
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
  seed="${2:-11}"
  [[ "$seed" =~ ^[0-9]+$ ]] || exit 2
  set -a
  source "$root/env/experiment.env"
  set +a
  [[ -n "${OPENAI_API_KEY:-}" && "$OPENAI_BASE_URL" == 'http://183.230.173.202:36789/v1' ]] || { echo 'Check local gateway settings' >&2; exit 2; }
  unset OPENROUTER_API_KEY
  python -B "$root/repro/check_setup.py"
  extra=()
  kind=probe
  split=train
  task=bbo
  official=bbo_noisy_continuous
  if [[ "$1" == *-inventory ]]; then
    task=inventory
    official=bbo_simopt_inventory
  elif [[ "$1" == *-graph ]]; then
    task=graph
    official=johnson1991_leighton_graph_coloring
  elif [[ "$1" == *-dcf ]]; then
    task=dcf
    official=finscope_dcf_valuation
  fi
  if [[ "$1" == --train-* ]]; then
    [[ "$#" -le 2 && "${MAX_VALID_VERSIONS:-}" == 8 ]] || exit 2
    extra=(--formal-train --search --search-versions 8)
    kind=train
  elif [[ "$1" == --search-* ]]; then
    versions="${3:-5}"
    [[ ( "$versions" =~ ^(5|8)$ || ( "$task" != bbo && "$versions" == 3 ) ) && "$#" -le 3 ]] || exit 2
    extra=(--search --search-versions "$versions")
    kind=search
  fi
  if [[ "$1" == --probe-iv ]]; then
    [[ "$#" -le 2 ]] || exit 2
    task=iv
    official=device_iv_regime_extrapolation
    split=test
    extra=(--search --search-versions 3 --iv-image "${MA_RSI_IV_IMAGE:?Missing qualified IV image}" --policy "$root/tmp/ma-rsi-test-probe-policy.json")
  fi
  if [[ "$task" == inventory ]]; then extra+=(--inventory); fi
  if [[ "$task" == graph ]]; then
    extra+=(--graph-image "${MA_RSI_GRAPH_IMAGE:?Set the image digest from the Graph starter log}")
  fi
  if [[ "$task" == dcf ]]; then
    extra+=(--dcf-image "${MA_RSI_DCF_IMAGE:?Set the image digest from the DCF starter log}")
  fi
  run="$root/repro/runner/outputs/${task}_${kind}_${seed}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
  if [[ "$kind" == train && "${MA_RSI_FORMAL_BATCH:-}" == 1 ]]; then
    run="$root/repro/runner/outputs/formal_train/${task}_${seed}"
  fi
  mkdir -p "$(dirname "$run")" "$root/tmp"
  printf 'RUN_DIR=%s\n' "$run"
  budget=$(python -c 'import sys,tomllib;print(int(tomllib.load(open(sys.argv[1],"rb"))["agent"]["timeout_sec"]))' "$root/rsi_exam_tasks/$split/$official/task.toml")
  rc=0
  timeout -k 5s "${budget}s" python -Bu "$root/repro/runner/bbo_probe.py" --seed "$seed" --output "$run" "${extra[@]}" 2>&1 | tee "$root/tmp/${run##*/}.log" || rc=$?
  if [[ "$rc" == 124 || "$rc" == 137 ]]; then
    python - "$run" <<'PYEND'
import json, os, subprocess, sys
from pathlib import Path
run = Path(sys.argv[1])
p = run/'summary.json'
if p.exists():
    result = json.loads(p.read_text())
    active = result.get('active_attempt')
    if active:
        subprocess.run(['docker','rm','-f',run.name.lower()+'-'+active], check=False)
    result.update(status='partial', stop_reason='official_deadline_or_kill')
    tmp = run/'summary.tmp'
    tmp.write_text(json.dumps(result, indent=2)+'\n')
    os.replace(tmp, p)
PYEND
  fi
  exit "$rc"
fi
echo 'Usage: run.sh --probe-bbo SEED | --search-bbo SEED [5|8] | --train-bbo SEED | --search-inventory SEED [3|5|8] | --train-inventory SEED | --search-graph SEED [3|5|8] | --train-graph SEED | --search-dcf SEED [3|5|8] | --train-dcf SEED | --probe-iv SEED' >&2
exit 2
