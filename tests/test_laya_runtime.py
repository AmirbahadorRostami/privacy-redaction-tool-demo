"""Fake SDK boundary tests; real pinned integration is recorded separately."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from redact.contracts import ContractError
from redact.detectors.laya import serialize_candidate
import redact.laya_runtime as module
from redact.laya_runtime import LocalLayaRuntime, RuntimeFailure, TokenOverflow
from redact.policy import load_policy
from redact.scanner import scan

POLICY = load_policy(Path(__file__).parents[1] / 'config/privacy-policy-v1.0.json')


class FakeAgent:
    def __init__(self):
        self.forward_count = 0
        self.encode_count = 0
        self.collapse = False
        self.device = 'mps'
        self.cpu_fallback_count = 0

    @staticmethod
    def _to_internal(question):
        return question

    def _encode_state(self, state, ids, internal, *, max_len, head_max_len):
        self.encode_count += 1
        # Only a fake SDK token boundary, independent of production preflight logic.
        full_head = list(range(10))
        head = full_head[:head_max_len]
        full = head + list(range(100, 120))
        return [{'ids': full[:max_len], 'markers': [1, 2, 3],
                 'options': {'options': 3, 'options_distinct': 2 if self.collapse else 3},
                 'state_stats': {'truncated': len(full) > max_len,
                                 'state_tokens_dropped': max(0, len(full)-max_len)}}]

    def predict(self, state, questions, **kwargs):
        self.forward_count += 1
        return {'answers': {'action': {'type': 'choice', 'choice': 'KEEP'}},
                'usage': {'input_tokens': 2500, 'state_tokens': 2400, 'output_tokens': 0,
                          'truncated': False, 'state_tokens_dropped': 0, 'truncated_questions': []}}


@pytest.fixture
def installation(tmp_path, monkeypatch):
    root = tmp_path/'model';root.mkdir()
    filenames = ('model.safetensors', 'rl_agent_config.json', 'config.json',
                 'encoder/config.json', 'tokenizer/tokenizer.json',
                 'tokenizer/tokenizer_config.json', 'README.md')
    hashes = {};assets = []
    for filename in filenames:
        path = root/filename;path.parent.mkdir(parents=True, exist_ok=True)
        value = ('fictional-local-asset:'+filename).encode();path.write_bytes(value)
        digest = sha256(value).hexdigest();hashes[filename] = digest
        assets.append({'asset_id': 'laya:'+filename, 'kind': 'model',
                       'source': f'https://huggingface.co/convaiinnovations/laya/resolve/{module.MODEL_REVISION}/{filename}',
                       'revision': module.MODEL_REVISION, 'filename': filename,
                       'license': 'Apache-2.0', 'sha256': digest})
    inventory = tmp_path/'assets.json';inventory.write_text(json.dumps({'schema_version': '1', 'assets': assets}))
    monkeypatch.setattr(module, 'PINNED_SHA256', hashes)
    agent = FakeAgent();loads = []
    def load(path, **kwargs):
        loads.append((path, kwargs));return agent
    sdk = SimpleNamespace(load=load)
    monkeypatch.setattr(module.importlib.metadata, 'version', lambda name: '0.4.31')
    def import_module(name):
        assert name == 'laya'
        return sdk
    monkeypatch.setattr(module.importlib, 'import_module', import_module)
    return root, inventory, agent, loads


def payload():
    text = 'My birthday is May 12.'
    return serialize_candidate(text, scan(text)[0], POLICY)


def check(runtime, **kwargs):
    p = payload()
    return runtime.check_budget(p['state'], p['questions'], max_len=kwargs.get('max_len', 4096),
                                head_max_len=kwargs.get('head_max_len', 192))


def test_model_is_lazy_then_loaded_once_from_verified_absolute_local_path(installation, monkeypatch):
    root, inventory, agent, loads = installation
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY'):
        monkeypatch.setenv(key, '0')
    runtime = LocalLayaRuntime(root, inventory, device='mps')
    assert loads == []
    check(runtime);check(runtime)
    assert loads == [(str(root.resolve()), {'device': 'mps', 'backend': 'eager'})]
    assert agent.forward_count == 0
    assert all(module.os.environ[k] == '1' for k in
               ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY'))
    p = payload();result = runtime.predict(p['state'], p['questions'], max_len=4096, head_max_len=192)
    assert result['answers']['action']['choice'] == 'KEEP' and agent.forward_count == 1


@pytest.mark.parametrize('change', ['changed-weight', 'changed-inventory-hash', 'revision', 'source',
                                   'missing-file', 'extra-file', 'symlink'])
def test_modified_or_wrong_checkpoint_inventory_fails_before_sdk_load(installation, change):
    root, inventory, agent, loads = installation
    if change == 'changed-weight':
        (root/'model.safetensors').write_text('changed')
    elif change in {'revision', 'source', 'changed-inventory-hash'}:
        doc = json.loads(inventory.read_text())
        if change == 'revision':doc['assets'][0]['revision'] = 'a'*40
        if change == 'source':doc['assets'][0]['source'] = 'https://example.org/different-checkpoint'
        if change == 'changed-inventory-hash':
            (root/'model.safetensors').write_text('changed')
            doc['assets'][0]['sha256'] = sha256(b'changed').hexdigest()
        inventory.write_text(json.dumps(doc))
    elif change == 'missing-file':(root/'config.json').unlink()
    elif change == 'extra-file':(root/'unexpected.bin').write_text('extra')
    else:
        original = root/'README.md';original.unlink();original.symlink_to(inventory)
    with pytest.raises(RuntimeFailure) as exc:
        check(LocalLayaRuntime(root, inventory))
    assert 'changed' not in str(exc.value) and loads == [] and agent.forward_count == 0


def test_unavailable_or_unpinned_package_never_loads_sdk(installation, monkeypatch):
    root, inventory, agent, loads = installation
    monkeypatch.setattr(module.importlib.metadata, 'version', lambda name: '0.4.32')
    with pytest.raises(RuntimeFailure):check(LocalLayaRuntime(root, inventory))
    assert loads == []


@pytest.mark.parametrize('limits', [{'max_len': 20}, {'head_max_len': 5}])
def test_exact_state_or_question_token_loss_is_rejected_before_forward(installation, limits):
    root, inventory, agent, loads = installation
    runtime = LocalLayaRuntime(root, inventory)
    with pytest.raises(TokenOverflow):check(runtime, **limits)
    assert agent.forward_count == 0


def test_collapsed_choices_are_rejected_before_forward(installation):
    root, inventory, agent, loads = installation;agent.collapse = True
    with pytest.raises(TokenOverflow):check(LocalLayaRuntime(root, inventory))
    assert agent.forward_count == 0


def test_loading_exception_is_sanitized_and_python_logs_are_suppressed(installation, monkeypatch, capsys, caplog):
    root, inventory, agent, loads = installation
    def load(*args, **kwargs):
        import logging
        print('fictional-private-sentinel');logging.error('fictional-private-sentinel')
        raise ValueError('fictional-private-sentinel')
    monkeypatch.setattr(module.importlib, 'import_module', lambda name: SimpleNamespace(load=load))
    with pytest.raises(RuntimeFailure) as exc:check(LocalLayaRuntime(root, inventory))
    assert 'fictional-private-sentinel' not in str(exc.value)
    assert capsys.readouterr() == ('', '') and not caplog.records


@pytest.mark.parametrize('device', ['cuda', '', None])
def test_unsupported_device_is_rejected_without_loading(installation, device):
    root, inventory, agent, loads = installation
    with pytest.raises(ContractError):LocalLayaRuntime(root, inventory, device=device)
    assert loads == []


def test_sdk_cannot_silently_change_the_requested_device(installation):
    root, inventory, agent, loads = installation
    agent.device = 'cpu'
    with pytest.raises(RuntimeFailure):check(LocalLayaRuntime(root, inventory, device='mps'))
    assert agent.forward_count == 0


@pytest.mark.parametrize('restored_device', ['mps', 'cpu'])
def test_cpu_retry_is_rejected_even_when_sdk_restores_requested_device(installation, restored_device):
    root, inventory, agent, loads = installation
    original = agent.predict
    def retry(state, questions, **kwargs):
        raw = original(state, questions, **kwargs)
        agent.cpu_fallback_count += 1
        agent.device = restored_device
        return raw
    agent.predict = retry
    runtime = LocalLayaRuntime(root, inventory)
    p = payload()
    with pytest.raises(RuntimeFailure):
        runtime.predict(p['state'], p['questions'], max_len=4096, head_max_len=192)
    assert agent.forward_count == 1


def test_later_candidate_cpu_retry_discards_earlier_successful_findings(installation):
    from redact.contracts import DetectorConfig
    from redact.detectors.laya import detect, LAYA_REVISION
    root, inventory, agent, loads = installation
    original = agent.predict
    def retry_later(state, questions, **kwargs):
        raw = original(state, questions, **kwargs)
        if agent.forward_count == 2:agent.cpu_fallback_count += 1
        return raw
    agent.predict = retry_later
    config = DetectorConfig('laya-base', LAYA_REVISION, POLICY.policy_id, POLICY.revision)
    diagnostics = {}
    d = detect('My birthday is May 12. The deadline is June 3.', POLICY, config,
               input_revision='fixture', runtime=LocalLayaRuntime(root, inventory), diagnostics=diagnostics)
    assert d.status == 'ERROR' and d.error_code == 'RUNTIME_UNAVAILABLE' and d.findings == ()
    assert diagnostics['decision_count'] == 2
    assert diagnostics['decisions'] == [{'candidate_id': 'c1', 'action': 'KEEP'},
                                        {'candidate_id': 'c2', 'error_code': 'RUNTIME_UNAVAILABLE'}]


@pytest.mark.parametrize('counter', [None, True, -1])
def test_invalid_fallback_observability_fails_before_forward(installation, counter):
    root, inventory, agent, loads = installation
    agent.cpu_fallback_count = counter
    runtime = LocalLayaRuntime(root, inventory)
    p = payload()
    with pytest.raises(RuntimeFailure):
        runtime.predict(p['state'], p['questions'], max_len=4096, head_max_len=192)
    assert agent.forward_count == 0
