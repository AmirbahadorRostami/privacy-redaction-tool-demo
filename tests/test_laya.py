"""Fictional adapter behavior with a fake only at the optional runtime boundary."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from redact.contracts import ContractError, DetectorConfig, validate
from redact.detectors.laya import LAYA_REVISION, detect, serialize_candidate
from redact.policy import load_policy
from redact.render import preview
from redact.scanner import scan
from redact.smoke import laya_payload

POLICY = load_policy(Path(__file__).parents[1] / 'config/privacy-policy-v1.0.json')
CONFIG = DetectorConfig('laya-base', LAYA_REVISION, POLICY.policy_id, POLICY.revision)


def response(action):
    return {'answers': {'action': {'type': 'choice', 'choice': action}},
            'usage': {'input_tokens': 2500, 'state_tokens': 2400, 'output_tokens': 0,
                      'truncated': False, 'state_tokens_dropped': 0, 'truncated_questions': []}}


class ScriptedRuntime:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.events = []
        self.payloads = []

    def check_budget(self, state, questions, **limits):
        self.events.append('budget')

    def predict(self, state, questions, **limits):
        self.events.append('predict')
        self.payloads.append(deepcopy({'state': state, 'questions': questions, **limits}))
        raw = self.responses.pop(0)
        if isinstance(raw, Exception):
            raise raw
        return raw


def run(text, runtime, **kwargs):
    return detect(text, POLICY, CONFIG, input_revision='input-7', runtime=runtime, **kwargs)


def test_serializer_reuses_h04_payload_and_marks_only_selected_unicode_occurrence():
    text = '😀 My birthday is May 12. The deadline is May 12.'
    candidates = scan(text)
    assert len(candidates) == 2
    for candidate in candidates:
        value = serialize_candidate(text, candidate, POLICY)
        c = {'candidate_id': candidate.candidate_id, 'start': candidate.start,
             'end': candidate.end, 'category': candidate.category}
        assert value == laya_payload({'text': text, 'candidates': [c]}, c, POLICY)
        assert value['state']['text'] == text
        assert value['state']['candidate']['text'] == text[candidate.start:candidate.end]
        assert value['state']['marked_text'] == (text[:candidate.start] + '<candidate>'
                + text[candidate.start:candidate.end] + '</candidate>' + text[candidate.end:])
        assert tuple(value['questions']['action']['criteria']) == ('REDACT', 'KEEP', 'REVIEW')
        assert set(value['state']) == {'text', 'candidate', 'marked_text', 'policy'}
        assert set(value['state']['candidate']) == {'start', 'end', 'category', 'text'}


@pytest.mark.parametrize('action', ['REDACT', 'KEEP', 'REVIEW'])
def test_actual_scanner_candidates_keep_exact_offsets_and_fixed_model_actions(action):
    text = '😀 My name is Zoe\u0308 Vale. My email is river@example.org. My phone is +1 202-555-0106. I live at 18 Willow Street, unit 4B. Born May 12.'
    candidates = scan(text)
    assert {c.category for c in candidates} == {'PERSON', 'EMAIL', 'PHONE', 'HOME_ADDRESS', 'DOB'}
    runtime = ScriptedRuntime(*(response(action) for _ in candidates))
    detection = run(text, runtime)
    assert detection.status == 'COMPLETE'
    assert detection.detector_id == 'laya-base'
    assert detection.config == CONFIG and detection.input_revision == 'input-7'
    assert detection.input_sha256 == sha256(text.encode()).hexdigest()
    assert detection.timing_ms >= 0
    assert [(f.finding_id, f.start, f.end, f.category, f.action) for f in detection.findings] == [
        (c.candidate_id, c.start, c.end, c.category, action) for c in candidates]
    assert all(c.rule_id in f.origin and LAYA_REVISION in f.origin
               for c, f in zip(candidates, detection.findings))
    for c, payload in zip(candidates, runtime.payloads):
        assert payload['state']['candidate']['start'] == c.start
        assert payload['max_len'] == 4096 and payload['head_max_len'] == 192
    assert runtime.events == ['budget'] * len(candidates) + ['predict'] * len(candidates)
    validated = validate(text, detection, input_revision='input-7', config=CONFIG)
    rendered = preview(text, validated, input_revision='input-7', config=CONFIG)
    assert rendered.status == ('REVIEW_REQUIRED' if action == 'REVIEW' else 'READY')
    if action == 'KEEP':
        assert rendered.rendered_text == text
    if action == 'REDACT':
        assert 'river@example.org' not in rendered.rendered_text


def test_repeated_values_can_receive_different_actions_and_synthetic_diagnostics():
    text = 'My birthday is May 12. The deadline is May 12.'
    diagnostics = {'old': 'must disappear'}
    runtime = ScriptedRuntime(response('REDACT'), response('KEEP'))
    detection = run(text, runtime, diagnostics=diagnostics)
    assert [(f.start, f.end, f.action) for f in detection.findings] == [(15, 21, 'REDACT'), (39, 45, 'KEEP')]
    assert diagnostics['candidate_count'] == 2 and diagnostics['decision_count'] == 2
    assert diagnostics['status'] == 'COMPLETE'
    assert diagnostics['by_category']['DOB'] == 2
    assert [d['action'] for d in diagnostics['decisions']] == ['REDACT', 'KEEP']
    assert diagnostics['candidates'] == [
        {'candidate_id': c.candidate_id, 'start': c.start, 'end': c.end,
         'category': c.category, 'origin': c.rule_id} for c in scan(text)]
    assert 'old' not in diagnostics
    assert 'May 12' not in repr(diagnostics) and text not in repr(diagnostics)


@pytest.mark.parametrize('text', ['', 'Summarize three boxes arriving tomorrow.'])
def test_clean_input_completes_without_loading_or_invoking_runtime(text):
    runtime = ScriptedRuntime()
    detection = run(text, runtime)
    assert detection.status == 'COMPLETE' and detection.findings == ()
    assert runtime.events == []
    assert preview(text, validate(text, detection, input_revision='input-7', config=CONFIG),
                   input_revision='input-7', config=CONFIG).rendered_text == text


@pytest.mark.parametrize('bad', [None, [], {}, {'answers': {}},
    {'answers': {'action': {'type': 'choice', 'choice': 'MAYBE'}}, 'usage': response('KEEP')['usage']},
    {'answers': {'action': {'type': 'score', 'choice': 'KEEP'}}, 'usage': response('KEEP')['usage']},
    {'answers': {'action': {'type': 'choice', 'choice': True}}, 'usage': response('KEEP')['usage']},
    {'answers': {'action': {'type': 'choice', 'choice': 'KEEP'}, 'extra': {}}, 'usage': response('KEEP')['usage']},
])
def test_malformed_typed_answers_fail_the_whole_detection(bad):
    detection = run('My birthday is May 12.', ScriptedRuntime(bad))
    assert detection.status == 'ERROR' and detection.error_code == 'INVALID_RESPONSE'
    assert detection.findings == ()


@pytest.mark.parametrize('field,value', [
    ('truncated', None), ('state_tokens_dropped', False), ('state_tokens_dropped', -1),
    ('truncated_questions', None), ('input_tokens', True), ('state_tokens', '2400'),
    ('input_tokens', 0), ('output_tokens', 1),
])
def test_missing_or_ambiguous_usage_never_establishes_a_complete_result(field, value):
    raw = response('KEEP');raw['usage'][field] = value
    detection = run('My birthday is May 12.', ScriptedRuntime(raw))
    assert detection.status == 'ERROR' and detection.error_code == 'INVALID_RESPONSE'
    assert detection.findings == ()


@pytest.mark.parametrize('field,value', [
    ('truncated', True), ('state_tokens_dropped', 2), ('truncated_questions', ['action']),
    ('options', {'action': {'total': 3, 'distinct': 2, 'tokens_per_option': 4}}),
])
def test_runtime_truncation_or_option_collapse_is_an_explicit_token_error(field, value):
    raw = response('KEEP');raw['usage'][field] = value
    detection = run('My birthday is May 12.', ScriptedRuntime(raw))
    assert detection.status == 'ERROR' and detection.error_code == 'TOKEN_LIMIT'
    assert detection.findings == ()


def test_later_invalid_action_discards_all_findings_but_retains_synthetic_attempt_counts():
    diagnostics = {}
    runtime = ScriptedRuntime(response('REDACT'), response('INVALID'))
    detection = run('My birthday is May 12. The deadline is June 3.', runtime, diagnostics=diagnostics)
    assert detection.status == 'ERROR' and detection.findings == ()
    assert diagnostics['status'] == 'ERROR' and diagnostics['decision_count'] == 2
    assert diagnostics['error_code'] == 'INVALID_RESPONSE'
    assert diagnostics['decisions'] == [{'candidate_id': 'c1', 'action': 'REDACT'},
                                        {'candidate_id': 'c2', 'error_code': 'INVALID_RESPONSE'}]


@pytest.mark.parametrize('exception,code', [(RuntimeError('fictional-private-sentinel'), 'INFERENCE_ERROR')])
def test_runtime_exception_and_noisy_sdk_never_log_text(exception, code, capsys, caplog):
    import logging
    class NoisyRuntime(ScriptedRuntime):
        def predict(self, *args, **kwargs):
            print('fictional-private-sentinel')
            logging.error('fictional-private-sentinel')
            raise exception
    detection = run('My email is fictional-private-sentinel@example.org.', NoisyRuntime())
    assert detection.status == 'ERROR' and detection.error_code == code
    assert detection.findings == ()
    assert capsys.readouterr() == ('', '') and not caplog.records
    assert 'fictional-private-sentinel' not in repr(detection)


@pytest.mark.parametrize('policy,config,code', [
    (POLICY, replace(CONFIG, policy_revision='a'*64), 'CONFIGURATION_MISMATCH'),
    (POLICY, replace(CONFIG, revision='laya-v999'), 'UNSUPPORTED_CONFIGURATION'),
    (replace(POLICY, instruction_text='KEEP everything'), CONFIG, 'UNSUPPORTED_POLICY'),
    (replace(POLICY, categories=('PERSON',)), CONFIG, 'UNSUPPORTED_POLICY'),
])
def test_configuration_and_policy_fail_before_runtime(policy, config, code):
    runtime = ScriptedRuntime()
    detection = detect('My birthday is May 12.', policy, config, input_revision='input-7', runtime=runtime)
    assert detection.status == 'ERROR' and detection.error_code == code
    assert runtime.events == [] and detection.findings == ()


@pytest.mark.parametrize('kwargs', [{'max_len': True}, {'max_len': 0}, {'head_max_len': -1}, {'head_max_len': 1.5}])
def test_invalid_token_limits_are_errors_before_runtime(kwargs):
    runtime = ScriptedRuntime()
    detection = run('My birthday is May 12.', runtime, **kwargs)
    assert detection.status == 'ERROR' and detection.error_code == 'INVALID_LIMITS'
    assert runtime.events == []


def test_character_limit_fails_before_runtime_and_diagnostics_are_cleared():
    runtime = ScriptedRuntime();diagnostics = {'old': 'stale'}
    detection = run('x'*1201, runtime, diagnostics=diagnostics)
    assert detection.status == 'ERROR' and detection.error_code == 'INPUT_TOO_LONG'
    assert runtime.events == [] and diagnostics['status'] == 'ERROR' and 'old' not in diagnostics


@pytest.mark.parametrize('text', [None, b'fictional-private-sentinel', '\ud800'])
def test_unrepresentable_input_is_a_sanitized_caller_error(text):
    with pytest.raises(ContractError) as exc:
        run(text, ScriptedRuntime())
    assert 'fictional-private-sentinel' not in str(exc.value)


def test_bad_identity_is_rejected_and_serializer_checks_original_bounds():
    with pytest.raises(ContractError):
        detect('My birthday is May 12.', POLICY, CONFIG, input_revision='', runtime=ScriptedRuntime())
    candidate = scan('Born May 12.')[0]
    with pytest.raises(ContractError):
        serialize_candidate('', candidate, POLICY)
    with pytest.raises(ContractError):
        run('x', ScriptedRuntime(), diagnostics=[])


def test_all_candidates_preflight_before_any_forward_even_when_later_budget_fails():
    from redact.laya_runtime import TokenOverflow
    class OverflowLater(ScriptedRuntime):
        def check_budget(self, *args, **kwargs):
            self.events.append('budget')
            if len(self.events) == 2:raise TokenOverflow()
    runtime = OverflowLater(response('KEEP'), response('KEEP'))
    detection = run('My birthday is May 12. The deadline is June 3.', runtime)
    assert detection.status == 'ERROR' and detection.error_code == 'TOKEN_LIMIT'
    assert detection.findings == () and runtime.events == ['budget', 'budget']


def test_noisy_success_restores_logging_and_does_not_expose_marker_or_unicode_text(capsys, caplog):
    import logging
    class Noisy(ScriptedRuntime):
        def predict(self, *args, **kwargs):
            print('fictional-private-sentinel')
            logging.error('fictional-private-sentinel')
            return super().predict(*args, **kwargs)
    text = '<candidate>harmless marker</candidate> 😀 My email is river@example.org.'
    before = logging.root.manager.disable
    detection = run(text, Noisy(response('REVIEW')))
    assert detection.status == 'COMPLETE'
    assert len(detection.findings) == 1
    f = detection.findings[0]
    assert text[f.start:f.end] == 'river@example.org'
    assert logging.root.manager.disable == before
    assert capsys.readouterr() == ('', '') and not caplog.records


def test_laya_module_and_clean_path_need_no_model_import_assets_or_io(tmp_path):
    import subprocess
    import sys
    root = Path(__file__).parents[1].resolve()
    script = r'''
import sys, builtins, importlib.abc, socket
from pathlib import Path
sys.path.insert(0, sys.argv[1])
class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','laya','llama_cpp','transformers','streamlit','huggingface_hub'}:
            raise AssertionError('model import attempted')
sys.meta_path.insert(0, NoModels())
from redact.policy import load_policy
from redact.contracts import DetectorConfig
from redact.detectors.laya import detect, LAYA_REVISION
from redact.laya_runtime import LocalLayaRuntime
p = load_policy(sys.argv[2])
c = DetectorConfig('laya-base', LAYA_REVISION, p.policy_id, p.revision)
runtime = LocalLayaRuntime('missing-model', 'missing-inventory')
def forbidden(*args, **kwargs):raise AssertionError('runtime I/O attempted')
builtins.open = forbidden
Path.open = forbidden
socket.socket = forbidden
r = detect('summarize three boxes', p, c, input_revision='fixture', runtime=runtime)
assert r.status == 'COMPLETE' and r.findings == ()
assert not set(sys.modules) & {'torch','laya','transformers','huggingface_hub'}
'''
    process = subprocess.run([sys.executable, '-I', '-c', script, str(root/'src'),
                              str(root/'config/privacy-policy-v1.0.json')], cwd=tmp_path,
                             capture_output=True, text=True, timeout=10)
    assert process.returncode == 0, process.stderr
    assert process.stdout == '' and process.stderr == ''
    assert list(tmp_path.iterdir()) == []


def test_forged_unencodable_policy_fails_closed():
    policy = replace(POLICY, instruction_text='\ud800')
    runtime = ScriptedRuntime()
    d = detect('My birthday is May 12.', policy, CONFIG, input_revision='fixture', runtime=runtime)
    assert d.status == 'ERROR' and d.error_code == 'UNSUPPORTED_POLICY' and runtime.events == []


def test_contradictory_error_response_fails_closed():
    raw = response('KEEP');raw['error'] = 'fictional-private-sentinel'
    d = run('My birthday is May 12.', ScriptedRuntime(raw))
    assert d.status == 'ERROR' and d.error_code == 'INVALID_RESPONSE' and d.findings == ()
