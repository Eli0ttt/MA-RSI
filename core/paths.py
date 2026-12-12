"""Project paths shared by the command-line entry points and workers."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / 'rsi_exam_tasks'
MANIFEST = TASKS / 'public_manifest.json'
STARTING_MAS = ROOT / 'configs' / 'mas'
OUTPUTS = ROOT / 'outputs'
TMP = ROOT / 'tmp'
