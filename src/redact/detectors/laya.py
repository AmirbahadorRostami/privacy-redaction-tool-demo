"""Base Laya typed decisions over unchanged shared-scanner proposals."""
from hashlib import sha256
from time import perf_counter

from ..contracts import (ACTIONS, CATEGORIES, ContractError, Detection, DetectorConfig,
                         Finding, _label, _require, _utf8, validate)
from ..laya_runtime import RuntimeFailure, TokenOverflow, quiet_runtime
from ..policy import Policy
from ..scanner import Candidate, MAX_INPUT_CHARS, scan
from ..smoke import laya_payload

LAYA_REVISION = 'laya-base-v1'
MAX_LEN = 4096
HEAD_MAX_LEN = 192
_POLICY_REVISION = 'eb04171b42caef2f93ad84af061dbec459962ef80998683fdc93bbd7b4da0d80'
_POLICY_TEXT_HASH = 'a1b2bdd3a07fa905dab312fe5bae27ac8d05213ba008a2b3b51d86506e2a6ef0'


def serialize_candidate(text, candidate, policy):
    """Reuse H04 payload with authoritative original occurrence coordinates.

    No annotation, action, reason or evaluation metadata is accepted. Literal
    marker-looking source text stays untouched; the explicit bounds select the
    occurrence. The model can still make a wrong but valid decision.
    """
    _utf8(text, 'text')
    _require(type(candidate) is Candidate and candidate.end <= len(text), 'candidate')
    _require(type(policy) is Policy, 'policy')
    value = {'candidate_id': candidate.candidate_id, 'start': candidate.start,
             'end': candidate.end, 'category': candidate.category}
    return laya_payload({'text': text, 'candidates': [value]}, value, policy)


def _action(raw):
    _require(type(raw) is dict and 'error' not in raw, 'runtime response')
    answers = raw.get('answers');usage = raw.get('usage')
    _require(type(answers) is dict and set(answers) == {'action'}
             and type(usage) is dict, 'typed response')
    for key in ('input_tokens', 'state_tokens', 'output_tokens', 'state_tokens_dropped'):
        _require(type(usage.get(key)) is int and usage[key] >= 0, 'token usage')
    _require(usage['input_tokens'] > 0 and usage['output_tokens'] == 0, 'token usage')
    _require(type(usage.get('truncated')) is bool
             and type(usage.get('truncated_questions')) is list, 'truncation usage')
    if (usage['truncated'] or usage['state_tokens_dropped']
            or usage['truncated_questions'] or usage.get('options')):
        raise TokenOverflow()
    answer = answers['action']
    _require(type(answer) is dict and answer.get('type') == 'choice'
             and type(answer.get('choice')) is str and answer['choice'] in ACTIONS,
             'typed action')
    return answer['choice']


def detect(text, policy, config, *, input_revision, runtime,
           max_len=MAX_LEN, head_max_len=HEAD_MAX_LEN, diagnostics=None):
    """Return a shared Detection, with no partial findings on any operational error.

    Runtime is an explicit optional-SDK boundary (normally LocalLayaRuntime).
    All scanner requests are preflighted before the first forward. Diagnostics
    are caller-owned, opt-in synthetic metadata and never written or logged here;
    candidate counts describe discovery, not gold recall or policy accuracy.
    """
    started = perf_counter()
    raw_text = _utf8(text, 'text')
    _require(type(config) is DetectorConfig, 'config')
    _require(type(policy) is Policy, 'policy')
    _label(input_revision, 'input_revision')
    _require(diagnostics is None or type(diagnostics) is dict, 'diagnostics')
    source_hash = sha256(raw_text).hexdigest()
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(candidate_count=0, decision_count=0, candidates=[],
                           by_category={c: 0 for c in CATEGORIES}, decisions=[], status='RUNNING')

    def error(code):
        if diagnostics is not None:
            diagnostics.update(status='ERROR', error_code=code)
        return Detection('laya-base', config, input_revision, source_hash, 'ERROR',
                         error_code=code, timing_ms=(perf_counter()-started)*1000)

    try:
        policy.validate_config(config)
    except ContractError:
        return error('CONFIGURATION_MISMATCH')
    if config.revision != LAYA_REVISION:
        return error('UNSUPPORTED_CONFIGURATION')
    try:
        supported = (policy.policy_id == 'privacy-policy-v1.0' and policy.version == '1.0'
                     and policy.revision == _POLICY_REVISION and policy.categories == CATEGORIES
                     and policy.actions == ACTIONS and type(policy.instruction_text) is str
                     and sha256(_utf8(policy.instruction_text, 'policy instructions')).hexdigest() == _POLICY_TEXT_HASH)
    except ContractError:
        supported = False
    if not supported:
        return error('UNSUPPORTED_POLICY')
    if any(type(v) is not int or v <= 0 for v in (max_len, head_max_len)):
        return error('INVALID_LIMITS')
    if len(text) > MAX_INPUT_CHARS:
        return error('INPUT_TOO_LONG')
    candidates = scan(text)
    if diagnostics is not None:
        diagnostics.update(candidate_count=len(candidates),
                           candidates=[{'candidate_id': c.candidate_id, 'start': c.start,
                                        'end': c.end, 'category': c.category, 'origin': c.rule_id}
                                       for c in candidates],
                           by_category={cat: sum(c.category == cat for c in candidates) for cat in CATEGORIES})
    payloads = [serialize_candidate(text, c, policy) for c in candidates]
    try:
        with quiet_runtime():
            for payload in payloads:
                runtime.check_budget(payload['state'], payload['questions'],
                                     max_len=max_len, head_max_len=head_max_len)
    except TokenOverflow:
        return error('TOKEN_LIMIT')
    except RuntimeFailure:
        return error('RUNTIME_UNAVAILABLE')
    except Exception:
        return error('INFERENCE_ERROR')
    findings = []
    for candidate, payload in zip(candidates, payloads):
        if diagnostics is not None:
            diagnostics['decision_count'] += 1
        try:
            with quiet_runtime():
                raw = runtime.predict(payload['state'], payload['questions'],
                                      max_len=max_len, head_max_len=head_max_len)
            action = _action(raw)
        except TokenOverflow:
            code = 'TOKEN_LIMIT'
        except ContractError:
            code = 'INVALID_RESPONSE'
        except RuntimeFailure:
            code = 'RUNTIME_UNAVAILABLE'
        except Exception:
            code = 'INFERENCE_ERROR'
        else:
            findings.append(Finding(candidate.candidate_id, candidate.start, candidate.end,
                                    candidate.category, action, f'{candidate.rule_id};{LAYA_REVISION}'))
            if diagnostics is not None:
                diagnostics['decisions'].append({'candidate_id': candidate.candidate_id, 'action': action})
            continue
        if diagnostics is not None:
            diagnostics['decisions'].append({'candidate_id': candidate.candidate_id, 'error_code': code})
        return error(code)
    detection = Detection('laya-base', config, input_revision, source_hash, 'COMPLETE',
                          tuple(findings), timing_ms=(perf_counter()-started)*1000)
    validate(text, detection, input_revision=input_revision, config=config)
    if diagnostics is not None:
        diagnostics['status'] = 'COMPLETE'
    return detection
