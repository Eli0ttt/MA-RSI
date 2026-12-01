#!/usr/bin/env bash
# Install the stage-zero settings and exercise the official public BBO starter.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
config=env/experiment.env
if [[ ! -f "$config" ]]; then
  install -m 600 env/experiment.env.example "$config"
fi
chmod 600 "$config"
python - "$config" <<'PY'
from pathlib import Path
import os
import re
import sys
from tempfile import NamedTemporaryFile

path = Path(sys.argv[1])
content = path.read_text()
for old, new in [('EVOMAS_PER_MODEL_CONCURRENCY', 'MA_RSI_PER_MODEL_CONCURRENCY'),
                 ('EVOMAS_MODEL_LOCK_DIR', 'MA_RSI_MODEL_LOCK_DIR')]:
    content = re.sub(r'^' + old + '=', new + '=', content, flags=re.M)
content = content.replace('/tmp/evomas_model_slots', '/tmp/ma_rsi_model_slots')
settings = dict(MAX_VALID_VERSIONS='8', MA_RSI_PER_MODEL_CONCURRENCY='2',
                MA_RSI_MODEL_LOCK_DIR="'/tmp/ma_rsi_model_slots'",
                OPENROUTER_BASE_URL="'https://openrouter.ai/api/v1'", OPENROUTER_API_KEY="''")
for key, default in settings.items():
    pattern = re.compile(r'^' + key + '=.*$', re.M)
    if not pattern.search(content):
        content = content.rstrip() + '\n' + key + '=' + default + '\n'
    elif key == 'MAX_VALID_VERSIONS':
        content = pattern.sub(key + '=' + default, content)
with NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
    tmp.write(content)
os.replace(tmp.name, path)
PY
set -a
source "$config"
set +a
python -B repro/check_setup.py
task='rsi_exam_tasks/train/bbo_noisy_continuous'
image='ma-rsi/bbo-public:66f5493'
read -r cpus memory deadline build_deadline < <(python - "$task/task.toml" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as stream:
    meta = tomllib.load(stream)
env = meta['environment']
print(env['cpus'], env['memory_mb'], int(meta['agent']['timeout_sec']), int(env['build_timeout_sec']))
PY
)
timeout "${build_deadline}s" docker build -q -t "$image" "$task/environment"
timeout "${deadline}s" docker run --rm --network none --cpus "$cpus" --memory "${memory}m" "$image" python /app/selfcheck.py --json
printf '%s\n' BBO_STARTER_OK
