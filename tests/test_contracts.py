"""Fictional contract cases; offsets are hand-counted Unicode code points."""
from dataclasses import replace
import importlib
import hashlib
import pytest


def api():
    from redact import contracts
    return contracts


def config():
    c = api()
    return c.DetectorConfig('rules', 'rules-v1', 'privacy-policy-v1.0', 'a' * 64)


def detection(text='😀 Born May 12. Due May 12.'):
    c = api()
    return c.Detection('rules', config(), 'input-1', hashlib.sha256(text.encode()).hexdigest(),
                       'COMPLETE', (c.Finding('birthday', 7, 13, 'DOB', 'REDACT', 'fixture'),
                                    c.Finding('deadline', 19, 25, 'DOB', 'KEEP', 'fixture')))


def test_contract_module_available():
    assert importlib.util.find_spec('redact.contracts') is not None


def test_unicode_and_repeated_occurrences_are_distinct():
    c = api()
    text = '😀 Born May 12. Due May 12.'
    result = c.validate(text, detection(), input_revision='input-1', config=config())
    assert [(text[f.start:f.end], f.action) for f in result.detection.findings] == [
        ('May 12', 'REDACT'), ('May 12', 'KEEP')]


@pytest.mark.parametrize('field,value', [('start', True), ('start', 1.0), ('start', -1),
    ('end', 0), ('end', '13'), ('category', 'DATE'), ('action', 'MASK'),
    ('origin', ''), ('finding_id', ' '), ('score', float('nan')), ('score', 1.1)])
def test_rejects_malformed_findings(field, value):
    with pytest.raises(ValueError):
        replace(detection().findings[0], **{field: value})


def test_bounds_checked_before_any_finding_is_accepted():
    c = api()
    bad = replace(detection(), findings=(*detection().findings,
                  c.Finding('invalid', 26, 27, 'PERSON', 'REDACT', 'fixture')))
    with pytest.raises(ValueError):
        c.validate('😀 Born May 12. Due May 12.', bad, input_revision='input-1', config=config())


@pytest.mark.parametrize('change', [dict(input_revision='input-2'), dict(input_sha256='b'*64),
    dict(config=api) ])
def test_stale_identity_rejected(change):
    c = api()
    if change.get('config') is api:
        change = dict(config=replace(config(), revision='rules-v2'))
    with pytest.raises(ValueError):
        c.validate('😀 Born May 12. Due May 12.', replace(detection(), **change),
                   input_revision='input-1', config=config())


@pytest.mark.parametrize('field,value', [('status','READY'), ('timing_ms',-1),
    ('timing_ms',float('inf')), ('input_revision',''), ('input_sha256','xyz')])
def test_detection_rejects_bad_metadata(field, value):
    with pytest.raises(ValueError):
        replace(detection(), **{field:value})


def test_error_is_not_review_and_empty_complete_is_valid():
    c = api()
    with pytest.raises(ValueError):
        replace(detection(), status='ERROR')
    with pytest.raises(ValueError):
        replace(detection(), error_code='TIMEOUT')
    with pytest.raises(ValueError):
        replace(detection(), status='ERROR', error_code='TIMEOUT')
    assert replace(detection(), findings=()).status == 'COMPLETE'
    error = replace(detection(), status='ERROR', error_code='TIMEOUT', findings=())
    assert c.validate('😀 Born May 12. Due May 12.', error,
                      input_revision='input-1', config=config()).detection.status == 'ERROR'


def test_mutable_findings_cannot_change_validated_record():
    c=api()
    findings=list(detection().findings)
    result=replace(detection(), findings=findings)
    findings.clear()
    assert len(result.findings)==2
    with pytest.raises(ValueError):
        replace(result, findings=(result.findings[0], result.findings[0]))


def preview():
    c=api()
    return c.Preview(config(), 'input-1', detection().input_sha256,
                     '😀 Born [DOB_1]. Due May 12.', frozenset(range(7,13)), (), 'READY')


def test_preview_revision_and_positions_validated():
    c=api()
    text='😀 Born May 12. Due May 12.'
    assert c.validate_preview(text, preview(), input_revision='input-1', config=config()).status=='READY'
    for changes in [dict(input_revision='late'),dict(config=replace(config(),revision='v2')),
                    dict(removed_positions={26}),dict(removed_positions={True})]:
        with pytest.raises(ValueError):
            c.validate_preview(text, replace(preview(), **changes), input_revision='input-1', config=config())


@pytest.mark.parametrize('changes', [dict(status='RUNNING'),dict(status='READY',unresolved_ids=('f1',)),
    dict(status='REVIEW_REQUIRED'),dict(status='ERROR'),dict(status='READY',error_code='TIMEOUT')])
def test_preview_status_invariants(changes):
    with pytest.raises(ValueError):
        replace(preview(), **changes)


def test_run_records_preserve_identity_and_require_aware_timestamps():
    c=api()
    manifest=c.RunManifest('run-fixture',config(),'code-rev','data-rev',
                           '2026-11-12T14:00:00-05:00','RUNNING',(('fixture','c'*64),))
    assert manifest.status=='RUNNING'
    with pytest.raises(ValueError):
        replace(manifest,started_at='2026-11-12T14:00:00')
    with pytest.raises(ValueError):
        replace(manifest,status='DONE')
    with pytest.raises(ValueError):
        replace(manifest,asset_hashes=(('fixture','bad'),))
    assert c.RunRecord('run-fixture','prompt-fixture',detection(),preview()).prompt_id=='prompt-fixture'
    with pytest.raises(ValueError):
        c.RunRecord('run-fixture','prompt-fixture',detection(),replace(preview(),input_revision='late'))


@pytest.mark.parametrize('category', ['PERSON','EMAIL','PHONE','HOME_ADDRESS','DOB'])
@pytest.mark.parametrize('action', ['REDACT','KEEP','REVIEW'])
def test_each_approved_category_and_action_accepts_original_span(category,action):
    c=api()
    f=c.Finding('fixture',0,1,category,action,'fixture')
    result=replace(detection(),findings=(f,))
    assert c.validate('😀 Born May 12. Due May 12.',result,
                      input_revision='input-1',config=config()).detection.findings==(f,)


@pytest.mark.parametrize('changes', [dict(config_id=''),dict(revision=''),
    dict(policy_id=''),dict(policy_revision='a'*63)])
def test_configuration_identity_cannot_be_incomplete(changes):
    with pytest.raises(ValueError):
        replace(config(),**changes)


def test_policy_configuration_change_invalidates_a_preview():
    c=api()
    changed=replace(config(),policy_revision='b'*64)
    with pytest.raises(ValueError):
        c.validate_preview('😀 Born May 12. Due May 12.',preview(),
                           input_revision='input-1',config=changed)


@pytest.mark.parametrize('field', ['score', 'timing_ms'])
def test_oversized_numeric_values_raise_sanitized_contract_errors(field):
    c=api()
    with pytest.raises(c.ContractError):
        if field=='score':
            replace(detection().findings[0],score=10**400)
        else:
            replace(detection(),timing_ms=10**400)


def test_unencodable_source_is_rejected_without_leaking_content():
    c=api()
    with pytest.raises(c.ContractError) as exc:
        c.validate('fictional sentinel\ud800',detection(),input_revision='input-1',config=config())
    assert 'fictional sentinel' not in str(exc.value)
