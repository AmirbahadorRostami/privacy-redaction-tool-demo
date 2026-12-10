"""Fictional rendering examples with hand-counted original Unicode offsets."""
from dataclasses import replace
from hashlib import sha256
from itertools import permutations

import pytest

from redact.contracts import (ContractError, Detection, DetectorConfig, Finding,
                              ValidatedDetection, validate)
from redact.render import resolve

CONFIG = DetectorConfig("fixture", "v1", "privacy-policy-v1.0", "a" * 64)


def finding(identifier, start, end, action="REDACT", category="PERSON"):
    return Finding(identifier, start, end, category, action, "fictional-fixture")


def detection(text, findings=(), **changes):
    record = Detection("fixture", CONFIG, "input-1", sha256(text.encode()).hexdigest(),
                       "COMPLETE", findings)
    return replace(record, **changes)


def validated(text, findings=()):
    return validate(text, detection(text, findings), input_revision="input-1", config=CONFIG)


def resolved(text, findings=()):
    return resolve(text, validated(text, findings), input_revision="input-1", config=CONFIG)


def summary(groups):
    return [(g.start, g.end, g.category, g.action, g.finding_ids) for g in groups]


def test_empty_findings_resolve_to_no_spans():
    assert resolved("clean fictional text") == ()


@pytest.mark.parametrize("action", ["REDACT", "KEEP", "REVIEW"])
def test_disjoint_and_adjacent_spans_stay_separate(action):
    # Accidentally treating adjacency as overlap destroys independent decisions.
    assert summary(resolved("abcdefghij", (finding("c", 7, 9, action),
        finding("b", 2, 4, action), finding("a", 0, 2, action)))) == [
        (0, 2, "PERSON", action, ("a",)), (2, 4, "PERSON", action, ("b",)),
        (7, 9, "PERSON", action, ("c",))]


def test_equivalent_duplicates_have_one_span_and_preserve_all_ids():
    a = finding("a", 1, 4)
    b = replace(a, finding_id="b", origin="second-fixture", score=0.5)
    assert summary(resolved("abcdefghij", (b, a))) == [
        (1, 4, "PERSON", "REDACT", ("a", "b"))]


def test_nested_and_transitive_redactions_merge_to_original_union():
    assert summary(resolved("abcdefghij", (finding("c", 5, 9),
        finding("inside", 1, 2), finding("b", 3, 7), finding("a", 0, 4)))) == [
        (0, 9, "PERSON", "REDACT", ("a", "inside", "b", "c"))]


def test_overlapping_categories_use_generic_entity_for_union():
    assert summary(resolved("abcdefghij", (finding("name", 0, 4),
        finding("home", 2, 8, category="HOME_ADDRESS")))) == [
        (0, 8, "ENTITY", "REDACT", ("name", "home"))]


@pytest.mark.parametrize("actions", [("REDACT", "KEEP"), ("KEEP", "REDACT"),
    ("REDACT", "REVIEW"), ("REVIEW", "REDACT"), ("KEEP", "REVIEW"),
    ("REVIEW", "KEEP"), ("REVIEW", "REVIEW")])
def test_conflicting_or_review_actions_make_whole_overlap_review(actions):
    assert summary(resolved("abcdefghij", (finding("a", 0, 5, actions[0]),
        finding("b", 3, 8, actions[1])))) == [
        (0, 8, "PERSON", "REVIEW", ("a", "b"))]


def test_keep_bridge_prevents_two_silent_partial_redactions():
    assert summary(resolved("abcdefghij", (finding("left", 0, 3),
        finding("bridge", 2, 7, "KEEP"), finding("right", 6, 9)))) == [
        (0, 9, "PERSON", "REVIEW", ("left", "bridge", "right"))]


def test_resolution_is_order_independent_and_keeps_detection_immutable():
    text = "abcdefghij"
    findings = (finding("z", 2, 6), finding("a", 2, 6), finding("keep", 8, 9, "KEEP"))
    original = validated(text, findings)
    for order in permutations(findings):
        assert summary(resolved(text, order)) == [
            (2, 6, "PERSON", "REDACT", ("a", "z")),
            (8, 9, "PERSON", "KEEP", ("keep",))]
    with pytest.raises(AttributeError):
        resolve(text, original, input_revision="input-1", config=CONFIG)[0].end = 9
    assert original.detection.findings == findings


@pytest.mark.parametrize("change", ["revision", "source", "config", "policy", "bounds"])
def test_resolver_revalidates_public_wrapper_before_using_any_span(change):
    text = "fictional sentinel"
    record = detection(text, (finding("first", 0, 3),))
    if change == "revision":
        record = replace(record, input_revision="late")
    elif change == "source":
        record = replace(record, input_sha256="b" * 64)
    elif change == "config":
        record = replace(record, config=replace(CONFIG, revision="v2"))
    elif change == "policy":
        record = replace(record, config=replace(CONFIG, policy_revision="b" * 64))
    else:
        record = replace(record, findings=(*record.findings, finding("bad", 1, 99)))
    with pytest.raises(ContractError) as exc:
        resolve(text, ValidatedDetection(record), input_revision="input-1", config=CONFIG)
    assert text not in str(exc.value)


@pytest.mark.parametrize("wrapper", [None, "fictional sentinel", 1,
    ValidatedDetection(None), ValidatedDetection("fictional sentinel")])
def test_resolver_rejects_invalid_wrapper_with_sanitized_contract_error(wrapper):
    with pytest.raises(ContractError) as exc:
        resolve("fictional sentinel", wrapper, input_revision="input-1", config=CONFIG)
    assert "fictional sentinel" not in str(exc.value)


def test_resolver_rejects_error_instead_of_suggesting_successful_empty_findings():
    text = "fictional sentinel"
    error = detection(text, status="ERROR", error_code="TIMEOUT")
    with pytest.raises(ContractError):
        resolve(text, ValidatedDetection(error), input_revision="input-1", config=CONFIG)


def rendered(text, findings=()):
    from redact.render import preview
    return preview(text, validated(text, findings), input_revision="input-1", config=CONFIG)


def test_render_preserves_unicode_crlf_and_different_actions_for_repeated_text():
    text = "😀 Born May 12. Due May 12.\r\nCafe\u0301"
    result = rendered(text, (finding("birth", 7, 13, category="DOB"),
                             finding("due", 19, 25, "KEEP", "DOB")))
    assert result.rendered_text == "😀 Born [DOB_1]. Due May 12.\r\nCafe\u0301"
    assert result.removed_positions == frozenset({7, 8, 9, 10, 11, 12})
    assert result.status == "READY"
    assert result.unresolved_ids == ()
    assert result.config == CONFIG
    assert result.input_revision == "input-1"
    assert result.input_sha256 == sha256(text.encode()).hexdigest()


def test_adjacent_and_disjoint_removals_use_original_order_and_coordinates():
    result = rendered("AB CD", (finding("last", 3, 5), finding("email", 1, 2, category="EMAIL"),
                               finding("first", 0, 1)))
    assert result.rendered_text == "[PERSON_1][EMAIL_1] [PERSON_2]"
    assert result.removed_positions == frozenset({0, 1, 3, 4})


@pytest.mark.parametrize("category", ["PERSON", "EMAIL", "PHONE", "HOME_ADDRESS", "DOB"])
def test_each_category_renders_with_its_typed_placeholder(category):
    result = rendered("fictional", (finding("one", 0, 9, category=category),))
    assert result.rendered_text == f"[{category}_1]"
    assert result.removed_positions == frozenset({0, 1, 2, 3, 4, 5, 6, 7, 8})


def test_exact_repeats_reuse_tokens_case_variants_differ_and_keep_does_not_allocate():
    result = rendered("Maya / Maya / MAYA / Maya", (finding("keep", 21, 25, "KEEP"),
        finding("upper", 14, 18), finding("again", 7, 11), finding("first", 0, 4)))
    assert result.rendered_text == "[PERSON_1] / [PERSON_1] / [PERSON_2] / Maya"
    assert result.removed_positions == frozenset({0, 1, 2, 3, 7, 8, 9, 10, 14, 15, 16, 17})


def test_same_value_in_different_categories_has_independent_tokens():
    result = rendered("x x x", (finding("person", 0, 1),
        finding("email", 2, 3, category="EMAIL"), finding("person-again", 4, 5)))
    assert result.rendered_text == "[PERSON_1] [EMAIL_1] [PERSON_1]"


def test_placeholder_literals_anywhere_in_source_are_skipped_and_repeats_reuse():
    text = "[PERSON_1] Maya [PERSON_3] Noah Maya"
    result = rendered(text, (finding("first", 11, 15), finding("second", 27, 31),
                             finding("again", 32, 36)))
    assert result.rendered_text == "[PERSON_1] [PERSON_2] [PERSON_3] [PERSON_4] [PERSON_2]"


def test_placeholder_literals_inside_a_removed_span_still_reserve_the_token():
    result = rendered("Maya [PERSON_1]", (finding("first", 0, 4), finding("literal", 5, 15)))
    assert result.rendered_text == "[PERSON_2] [PERSON_3]"


def test_overlapping_removal_union_is_rendered_once_with_generic_category():
    result = rendered("abcdefghij", (finding("name", 0, 5),
        finding("address", 3, 8, category="HOME_ADDRESS")))
    assert result.rendered_text == "[ENTITY_1]ij"
    assert result.removed_positions == frozenset({0, 1, 2, 3, 4, 5, 6, 7})


def test_equivalent_duplicates_render_one_placeholder():
    result = rendered("Maya", (finding("a", 0, 4), finding("b", 0, 4)))
    assert result.rendered_text == "[PERSON_1]"
    assert result.removed_positions == frozenset({0, 1, 2, 3})


@pytest.mark.parametrize("middle", ["KEEP", "REVIEW"])
def test_conflict_components_stay_visible_with_every_id_unresolved(middle):
    result = rendered("abcdefghij", (finding("left", 0, 3),
        finding("bridge", 2, 7, middle), finding("right", 6, 9)))
    assert result.rendered_text == "abcdefghij"
    assert result.removed_positions == frozenset()
    assert result.status == "REVIEW_REQUIRED"
    assert result.unresolved_ids == ("left", "bridge", "right")


def test_independent_redactions_render_while_review_stays_visible_and_unnumbered():
    result = rendered("abcdefghij", (finding("first", 0, 4),
        finding("review", 4, 6, "REVIEW"), finding("last", 7, 9)))
    assert result.rendered_text == "[PERSON_1]efg[PERSON_2]j"
    assert result.removed_positions == frozenset({0, 1, 2, 3, 7, 8})
    assert result.unresolved_ids == ("review",)
    assert result.status == "REVIEW_REQUIRED"


def test_overlapping_keeps_change_no_text_or_review_state():
    result = rendered("abcdefghij", (finding("a", 0, 5, "KEEP"),
        finding("b", 3, 8, "KEEP", "HOME_ADDRESS")))
    assert result.rendered_text == "abcdefghij"
    assert result.removed_positions == frozenset()
    assert result.unresolved_ids == ()
    assert result.status == "READY"


def test_empty_complete_preserves_empty_source():
    result = rendered("")
    assert result.rendered_text == ""
    assert result.removed_positions == frozenset()
    assert result.unresolved_ids == ()
    assert result.status == "READY"


def test_placeholder_maps_are_local_to_each_preview_call():
    assert rendered("Maya Noah", (finding("a", 0, 4), finding("b", 5, 9))).rendered_text == "[PERSON_1] [PERSON_2]"
    assert rendered("Noah", (finding("one", 0, 4),)).rendered_text == "[PERSON_1]"


def test_rendering_is_independent_of_detector_finding_order():
    findings = (finding("c", 7, 9), finding("a", 0, 3), finding("b", 2, 5))
    for order in permutations(findings):
        result = rendered("abcdefghij", order)
        assert result.rendered_text == "[PERSON_1]fg[PERSON_2]j"
        assert result.removed_positions == frozenset({0, 1, 2, 3, 4, 7, 8})


@pytest.mark.parametrize("change", ["revision", "source", "config", "policy", "bounds"])
def test_preview_revalidates_all_findings_and_identity_before_any_rendering(change):
    from redact.render import preview
    text = "fictional sentinel"
    record = detection(text, (finding("first", 0, 3),))
    if change == "revision":
        record = replace(record, input_revision="late")
    elif change == "source":
        record = replace(record, input_sha256="b" * 64)
    elif change == "config":
        record = replace(record, config=replace(CONFIG, revision="v2"))
    elif change == "policy":
        record = replace(record, config=replace(CONFIG, policy_revision="b" * 64))
    else:
        record = replace(record, findings=(*record.findings, finding("bad", 1, 99)))
    with pytest.raises(ContractError) as exc:
        preview(text, ValidatedDetection(record), input_revision="input-1", config=CONFIG)
    assert text not in str(exc.value)


@pytest.mark.parametrize("wrapper", [None, "fictional sentinel", 1,
    ValidatedDetection(None), ValidatedDetection("fictional sentinel")])
def test_preview_rejects_invalid_wrapper_with_sanitized_contract_error(wrapper):
    from redact.render import preview
    with pytest.raises(ContractError) as exc:
        preview("fictional sentinel", wrapper, input_revision="input-1", config=CONFIG)
    assert "fictional sentinel" not in str(exc.value)


@pytest.mark.parametrize("code", ["TIMEOUT", "INVALID_FINDINGS", "INPUT_TOO_LONG"])
def test_detector_error_clears_preview_and_preserves_failure_identity(code):
    from redact.render import preview
    text = "fictional sentinel"
    record = detection(text, status="ERROR", error_code=code)
    result = preview(text, ValidatedDetection(record), input_revision="input-1", config=CONFIG)
    assert result.status == "ERROR"
    assert result.error_code == code
    assert result.rendered_text == ""
    assert result.removed_positions == frozenset()
    assert result.unresolved_ids == ()
    assert result.input_revision == "input-1"
    assert result.input_sha256 == record.input_sha256
    assert result.config == CONFIG


def test_actual_rules_output_flows_through_validation_and_automatic_preview():
    from redact.detectors.rules import detect, RULES_REVISION, SUPPORTED_POLICY_REVISION
    from redact.policy import load_policy
    from redact.render import preview
    policy = load_policy("config/privacy-policy-v1.0.json", expected_revision=SUPPORTED_POLICY_REVISION)
    config = DetectorConfig("rules", RULES_REVISION, policy.policy_id, policy.revision)
    text = "My birthday is May 12. The deadline is May 12."
    record = detect(text, policy, config, input_revision="rules-1")
    checked = validate(text, record, input_revision="rules-1", config=config)
    result = preview(text, checked, input_revision="rules-1", config=config)
    assert result.rendered_text == "My birthday is [DOB_1]. The deadline is May 12."
    assert result.removed_positions == frozenset({15, 16, 17, 18, 19, 20})
    assert result.status == "READY"


def test_combining_sequences_are_not_normalized_or_measured_as_utf8_bytes():
    result = rendered("e\u0301 😀 e\u0301", (finding("first", 0, 2), finding("again", 5, 7)))
    assert result.rendered_text == "[PERSON_1] 😀 [PERSON_1]"
    assert result.removed_positions == frozenset({0, 1, 5, 6})


def test_generic_placeholder_collisions_use_the_same_reservation_rule():
    result = rendered("[ENTITY_1] abc", (finding("name", 11, 13),
        finding("email", 12, 14, category="EMAIL")))
    assert result.rendered_text == "[ENTITY_1] [ENTITY_2]"
    assert result.removed_positions == frozenset({11, 12, 13})


@pytest.mark.parametrize("entrypoint", [resolve, pytest.param(None, id="preview")])
@pytest.mark.parametrize("text", [None, b"fictional sentinel", "fictional sentinel\ud800"])
def test_invalid_source_errors_do_not_expose_prompt_content(entrypoint, text):
    from redact.render import preview
    with pytest.raises(ContractError) as exc:
        (entrypoint or preview)(text, validated("clean"), input_revision="input-1", config=CONFIG)
    assert "fictional sentinel" not in str(exc.value)
    assert "\ud800" not in str(exc.value)


def test_rendering_has_no_console_or_log_output_on_success_error_or_rejection(capsys, caplog):
    from redact.render import preview
    text = "fictional sentinel"
    rendered(text, (finding("one", 0, 9),))
    error = detection(text, status="ERROR", error_code="TIMEOUT")
    preview(text, ValidatedDetection(error), input_revision="input-1", config=CONFIG)
    with pytest.raises(ContractError):
        preview(text, validated(text), input_revision="late", config=CONFIG)
    assert capsys.readouterr() == ("", "")
    assert not caplog.records


def test_rendering_runs_without_model_imports_assets_network_or_runtime_io(tmp_path):
    from pathlib import Path
    import subprocess
    import sys
    root = Path(__file__).parents[1].resolve()
    script = r'''
import sys, builtins, importlib.abc, socket
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','laya','llama_cpp','transformers','streamlit','huggingface_hub'}:
            raise AssertionError('model/UI import attempted')
sys.meta_path.insert(0, NoModels())
from redact.policy import load_policy
from redact.contracts import DetectorConfig, validate, ContractError
from redact.detectors.rules import detect, RULES_REVISION
from redact.render import preview
policy = load_policy(sys.argv[2])
config = DetectorConfig('rules', RULES_REVISION, policy.policy_id, policy.revision)
def forbidden(*args, **kwargs):
    raise AssertionError('runtime I/O attempted')
builtins.open = forbidden
Path.open = forbidden
socket.socket = forbidden
text = 'My birthday is May 12. The deadline is May 12.'
detection = detect(text, policy, config, input_revision='fictional-1')
validated = validate(text, detection, input_revision='fictional-1', config=config)
result = preview(text, validated, input_revision='fictional-1', config=config)
assert result.rendered_text == 'My birthday is [DOB_1]. The deadline is May 12.'
assert result.status == 'READY'
try:
    preview(text, validated, input_revision='late', config=config)
except ContractError:
    pass
else:
    raise AssertionError('stale preview accepted')
assert not set(sys.modules) & {'torch','laya','llama_cpp','transformers','streamlit','huggingface_hub'}
'''
    process = subprocess.run([sys.executable, "-I", "-c", script, str(root / "src"),
        str(root / "config/privacy-policy-v1.0.json")], cwd=tmp_path, text=True,
        capture_output=True, timeout=10)
    assert process.returncode == 0, process.stderr
    assert process.stdout == "" and process.stderr == ""
    assert list(tmp_path.iterdir()) == []
