"""Loader boundaries; no model inputs or benchmark labels."""
import hashlib
import json
from pathlib import Path
from dataclasses import replace
import pytest
from redact import contracts as c

ROOT=Path(__file__).resolve().parents[1]
POLICY=ROOT/'config/privacy-policy-v1.0.json'


def loader():
    from redact import policy
    return policy.load_policy


def test_policy_config_exists():
    assert POLICY.is_file()


def test_loads_approved_policy_and_binds_configuration():
    p=loader()(POLICY, expected_policy_id='privacy-policy-v1.0')
    assert p.policy_id=='privacy-policy-v1.0'
    assert p.revision==hashlib.sha256(POLICY.read_bytes()).hexdigest()
    assert p.categories==('PERSON','EMAIL','PHONE','HOME_ADDRESS','DOB')
    assert p.actions==('REDACT','KEEP','REVIEW')
    approved=(ROOT/'docs/privacy-policy.md').read_text().split('## 1. Purpose and scope\n',1)[1].split('## 9. H02',1)[0]
    assert p.instruction_text=='## 1. Purpose and scope\n'+approved.rstrip()+'\n'
    p.validate_config(c.DetectorConfig('rules','v1',p.policy_id,p.revision))
    with pytest.raises(ValueError):
        p.validate_config(c.DetectorConfig('rules','v1',p.policy_id,'b'*64))


@pytest.mark.parametrize('change', [dict(schema_version='2'),dict(version='2.0'),
    dict(policy_id='other'),dict(categories=['PERSON']),dict(actions=['KEEP']),
    dict(instruction_text=' '),dict(unknown='extra')])
def test_rejects_invalid_policy_shape(tmp_path,change):
    payload=json.loads(POLICY.read_text());payload.update(change)
    path=tmp_path/'policy.json';path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        loader()(path)


def test_rejects_stale_policy_and_config(tmp_path):
    p=loader()(POLICY)
    for kwargs in [dict(expected_policy_id='privacy-policy-v2.0'),dict(expected_revision='f'*64)]:
        with pytest.raises(ValueError):
            loader()(POLICY,**kwargs)
    with pytest.raises(ValueError):
        p.validate_config(c.DetectorConfig('rules','v1','privacy-policy-v2.0',p.revision))
    path=tmp_path/'changed.json';path.write_bytes(POLICY.read_bytes()+b'\n')
    with pytest.raises(ValueError):
        loader()(path,expected_revision=p.revision)


@pytest.mark.parametrize('data', ['{', '[]', '{"schema_version":"1","schema_version":"1"}', '\ufeff{}'])
def test_invalid_json_is_sanitized(tmp_path,data):
    path=tmp_path/'policy.json';path.write_text(data)
    with pytest.raises(ValueError) as exc:
        loader()(path)
    assert data not in str(exc.value)


def test_missing_policy_is_sanitized(tmp_path):
    with pytest.raises(ValueError) as exc:
        loader()(tmp_path/'fictional-secret.json')
    assert 'fictional-secret' not in str(exc.value)


def test_unencodable_instructions_are_rejected(tmp_path):
    payload=json.loads(POLICY.read_text())
    payload['instruction_text']='fictional sentinel\ud800'
    path=tmp_path/'policy.json';path.write_text(json.dumps(payload))
    with pytest.raises(c.ContractError) as exc:
        loader()(path)
    assert 'fictional sentinel' not in str(exc.value)
