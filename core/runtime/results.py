"""Batch projections of the individual run records."""
import csv

from core.experience.observation import read
from core.runtime.layout import directory_guard, run_key
from core.search.protocol import read_protocol, write_json

FIELDS = ('run_id','task','replicate','split','status','stage','stop_reason','n_configs',
          'valid_versions','attempts','calls_used','elapsed_seconds','best_visible','hidden_score',
          'visible_total_conflicts','original_metric','normalised_score','target_score',
          'first_target_attempt','first_target_seconds','first_target_requests')


def sync_results(run):
    status = read(run/'run.json')
    protocol = read_protocol(run)
    batch = run.parent
    key = run_key(protocol)
    csv_path = batch/'results.csv'
    index = batch/'batch_summary.json'
    with directory_guard(batch):
        records = {}
        if csv_path.is_file():
            with csv_path.open(newline='') as stream:
                records = {row['run_id']:row for row in csv.DictReader(stream)}
        records[key] = dict({field:status.get(field) for field in FIELDS},run_id=key)
        stage = csv_path.with_suffix('.tmp')
        with stage.open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(records[k] for k in sorted(records))
        stage.replace(csv_path)
        summary = read(index) if index.is_file() else {}
        selection = run/'public_selection.json'
        state = read(selection)['status'] if status['status']=='completed' and selection.is_file() else status['status']
        summary[key] = dict(task=protocol['task'],status=state,versions=status['valid_versions'],
                            attempts=status['attempts'])
        write_json(index,summary)
