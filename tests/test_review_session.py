"""Exercise review over validated automatic results using fictional offsets."""
from dataclasses import replace
from hashlib import sha256

import pytest

from redact.contracts import ContractError, Detection, DetectorConfig, Finding, validate
from redact.render import preview
from redact.session import ReviewSession


CONFIG = DetectorConfig("rules", "rules-test", "fictional-policy", "a" * 64)


def automatic(request, findings=(), error_code=None):
    identity = {"input_revision": request.revision, "config": request.config}
    detection = Detection(request.detector_id, request.config, request.revision,
                          sha256(request.text.encode()).hexdigest(),
                          "ERROR" if error_code else "COMPLETE", findings, error_code)
    validated = validate(request.text, detection, **identity)
    return detection, preview(request.text, validated, **identity)


@pytest.mark.parametrize(("action", "expected"), [
    ("KEEP", "🔎 nova twin!"),
    ("REDACT", "🔎 [ENTITY_1]!"),
])
def test_resolving_a_conflict_applies_to_the_entire_overlap(action, expected):
    session = ReviewSession()
    request = session.begin("🔎 nova twin!", "rules", CONFIG)
    findings = (Finding("left", 2, 7, "PERSON", "REVIEW", "fixture"),
                Finding("right", 5, 11, "HOME_ADDRESS", "KEEP", "fixture"))
    detection, original_preview = automatic(request, findings)
    assert session.accept(request, detection, original_preview)
    first = session.result
    assert first.preview.unresolved_ids == ("left", "right")
    with pytest.raises(ContractError, match="export status"):
        session.export(first.view_id)
    with pytest.raises(ContractError, match="review group"):
        session.set_action(first.view_id, ("left",), action)
    assert session.result is first

    session.set_action(first.view_id, first.groups[0].finding_ids, action)
    corrected = session.result
    assert corrected.automatic is detection
    assert corrected.corrected.findings == tuple(replace(item, action=action) for item in findings)
    assert session.export(corrected.view_id) == expected
    assert corrected.preview.removed_positions == (set(range(2, 11)) if action == "REDACT" else set())
    with pytest.raises(ContractError, match="current review"):
        session.export(first.view_id)


def test_occurrence_uses_exact_overlapping_matches_and_rejects_invalid_evidence():
    session = ReviewSession()
    request = session.begin("🔎 aaaa.", "rules", CONFIG)
    assert session.accept(request, *automatic(request))
    first = session.result
    for quote, occurrence, category in (
        ("AAA", 2, "PERSON"), ("aaa", 3, "PERSON"), ("aaa", True, "PERSON"),
        ("", 1, "PERSON"), ("aaa", 2, "UNKNOWN"),
    ):
        with pytest.raises(ContractError):
            session.add_redaction(first.view_id, quote, occurrence, category)
        assert session.result is first

    session.add_redaction(first.view_id, "aaa", 2, "PERSON")
    current = session.result
    assert current.preview.removed_positions == {3, 4, 5}
    assert current.automatic.findings == ()
    assert current.corrected.findings[0].origin == "manual"
    assert session.export(current.view_id) == "🔎 a[PERSON_1]."
    with pytest.raises(ContractError, match="current review"):
        session.export(first.view_id)


def test_reset_retry_and_configuration_change_drop_pending_results_and_exports():
    session = ReviewSession()
    old = session.begin("Fictional.", "rules", CONFIG)
    payload = automatic(old)
    session.reset()
    assert not session.accept(old, *payload)
    same_inputs = session.begin(old.text, old.detector_id, old.config)
    assert not session.accept(old, *payload)
    assert session.accept(same_inputs, *automatic(same_inputs))
    previous_view = session.result.view_id

    changed = session.begin(old.text, old.detector_id, replace(CONFIG, revision="rules-other"))
    assert not session.accept(same_inputs, *automatic(same_inputs))
    with pytest.raises(ContractError, match="current review"):
        session.export(previous_view)

    assert session.accept(changed, *automatic(changed, error_code="RUNTIME_UNAVAILABLE"))
    current = session.result
    assert current.preview.status == "ERROR"
    assert not session.accept(changed, *automatic(changed))
    with pytest.raises(ContractError, match="current review"):
        session.export(current.view_id)


def test_session_rejects_a_ready_preview_that_skips_a_required_review():
    session = ReviewSession()
    request = session.begin("The date is May 12.", "rules", CONFIG)
    detection, proposed = automatic(request, (Finding("date", 12, 18, "DOB", "REVIEW", "fixture"),))
    incomplete = replace(proposed, status="READY", unresolved_ids=())
    with pytest.raises(ContractError, match="unresolved findings"):
        session.accept(request, detection, incomplete)
    assert session.result is None
