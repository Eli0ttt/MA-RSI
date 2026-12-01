"""Project only the audited development policy into a Test selector input."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

SCHEMA = 'ma-rsi-development-policy-v1'


def frozen_policy(audit, revision):
    if (audit['scope']!='development_probes_only' or audit['revision']!=revision
            or audit['active_rules']!=[] or audit['validation_status']!='untested_no_trigger'
            or audit['trigger_count']!=0 or audit['paired_effect'] is not None):
        raise ValueError('Unexpected audit state for the empty-policy qualification')
    return dict(schema=SCHEMA, revision=revision, active_rules=[])


def selector_context(arm, revision, path=None, digest=None):
    if arm=='control':
        if path is not None or digest is not None:
            raise ValueError('Control takes no Train input')
        return {}
    if arm!='transfer' or path is None or digest is None:
        raise ValueError('Transfer requires a pinned policy')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError('Frozen policy digest differs')
    policy = json.loads(data)
    if policy!=dict(schema=SCHEMA,revision=revision,active_rules=[]):
        raise ValueError('Unexpected policy schema, rules or payload')
    # No activated rule means exactly the same model-visible context as control.
    return {}


def prepare(audit_file, manifest_file, output):
    revision=json.loads(manifest_file.read_text())['revision']
    audit=json.loads(audit_file.read_text())
    data=(json.dumps(frozen_policy(audit,revision),sort_keys=True)+'\n').encode()
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temp=Path(stream.name)
        stream.write(data)
    try:
        try:
            os.link(temp,output)
        except FileExistsError:
            if output.read_bytes()!=data:
                raise ValueError('A different snapshot already exists')
    finally:
        temp.unlink()
    digest=hashlib.sha256(data).hexdigest()
    if selector_context('control',revision)!=selector_context('transfer',revision,output,digest):
        raise ValueError('Unexpected selector context difference')
    print('TEST_POLICY_OK active_rules=0 context_equal=true sha256='+digest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('audit','manifest','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    prepare(a.audit,a.manifest,a.output)
