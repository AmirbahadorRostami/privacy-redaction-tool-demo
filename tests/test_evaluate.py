from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import pytest

from redact.contracts import ContractError, Detection, DetectorConfig, Finding, RunRecord, validate
from redact.evaluate import score_previews
from redact.render import preview


POLICY_ID = "fictional-policy"
POLICY_REVISION = "a" * 64
CONFIGS = tuple(DetectorConfig(name, "v1", POLICY_ID, POLICY_REVISION)
                for name in ("rules", "laya-base", "qwen"))


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def example(prompt_id, text, *, sensitive=(), safe=(), split="dev", stratum="mixed"):
    task = "Summarize the arrangements."
    row = {
        "prompt_id": prompt_id, "text": text, "task_instruction": task,
        "policy_id": POLICY_ID, "policy_revision": POLICY_REVISION, "split": split,
        "family_id": f"family-{prompt_id}", "source_group_id": f"source-{prompt_id}",
        "stratum": stratum,
    }
    label = {
        "prompt_id": prompt_id, "text_sha256": digest(text),
        "task_instruction_sha256": digest(task), "reviewed": True,
        "rationale": "Fictional known-answer case.",
        "spans": [{"start": start, "end": end, "quote": text[start:end],
                   "category": category, "action": action}
                  for start, end, category, action in sensitive],
        "safe_details": [{"start": start, "end": end, "quote": text[start:end],
                          "rationale": "Needed for the fictional task."} for start, end in safe],
    }
    return row, label


def score(examples, records, configs=None, *, kind="adjudicated", split="dev"):
    if configs is None:
        configs = {CONFIGS[0]: "rules"}
    rows, labels = zip(*examples)
    bundle = {"schema_version": 1, "kind": kind, "policy_id": POLICY_ID,
              "policy_revision": POLICY_REVISION, "examples": list(labels)}
    if kind == "adjudicated":
        bundle["reviewer_ids"] = ["fixture-one", "fixture-two"]
    else:
        bundle["reviewer_id"] = "fixture-one"
        bundle["examples"] = [{key: value for key, value in label.items() if key != "rationale"}
                              for label in labels]
    return score_previews({"schema_version": 1, "prompts": list(rows)}, bundle, records,
                          configurations=configs, split=split)


def attempt(row, *spans, config=CONFIGS[0], error=None):
    text = row["text"]
    findings = tuple(Finding(str(index), start, end, category, action, "fixture")
                     for index, (start, end, category, action) in enumerate(spans))
    detection = Detection(config.config_id, config, "r1", digest(text),
                          "ERROR" if error else "COMPLETE", findings, error)
    validated = validate(text, detection, input_revision="r1", config=config)
    rendered = preview(text, validated, input_revision="r1", config=config)
    return RunRecord("fictional-run", row["prompt_id"], detection, rendered)


def rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if denominator else None}


BIRTHDAY = (5, 11, "DOB", "REDACT")
DEADLINE = (17, 23, "DOB", "REDACT")


@pytest.fixture
def birthday():
    return example("birthday", "Born May 12. Due June 3.", sensitive=[BIRTHDAY], safe=[(17, 23)])


@pytest.mark.parametrize("findings,exposed,damaged,workflow", [
    ([BIRTHDAY], 0, 0, "READY"),
    ([(5, 8, "DOB", "REDACT"), DEADLINE], 1, 1, "READY"),
    ([(5, 11, "DOB", "REVIEW")], 1, 0, "REVIEW_REQUIRED"),
    ([], 1, 0, "READY"),
    ([(5, 8, "DOB", "REDACT"), (8, 11, "DOB", "REDACT")], 0, 0, "READY"),
])
def test_known_answers(birthday, findings, exposed, damaged, workflow):
    report = score([birthday], [attempt(birthday[0], *findings)])
    summary = report["configurations"]["rules"]
    valid = summary["valid_preview_scores"]
    row = report["attempts"][0]
    assert valid["residual_exposure"] == rate(exposed, 1)
    assert valid["required_detail_damage"] == rate(damaged, 1)
    assert valid["exposure_by_category"]["DOB"] == rate(exposed, 1)
    assert valid["exposure_by_category"]["EMAIL"] == rate(0, 0)
    assert row["status"] == workflow
    assert row["unresolved_findings"] == int(workflow == "REVIEW_REQUIRED")
    assert summary["workflow"]["automatic_export"] == rate(int(workflow == "READY"), 1)
    assert valid["prompt_leakage"] == rate(exposed, 1)
    assert valid["automatic_export_leakage"] == (
        rate(exposed, 1) if workflow == "READY" else rate(0, 0))


def test_unicode_repeated_occurrence_and_half_open_boundaries():
    mixed = example("unicode", "🙂May 12 and May 12.", sensitive=[(1, 7, "DOB", "REDACT")],
                    safe=[(12, 18)])
    report = score([mixed], [attempt(mixed[0], (12, 13, "DOB", "REDACT"))])
    row = report["attempts"][0]
    assert (row["exposed_spans"], row["damaged_safe_details"]) == (1, 1)
    report = score([mixed], [attempt(mixed[0], (1, 7, "EMAIL", "REDACT"), (11, 12, "DOB", "REDACT"))])
    row = report["attempts"][0]
    assert (row["exposed_spans"], row["damaged_safe_details"]) == (0, 0)
    assert row["exposure_by_category"]["DOB"] == rate(0, 1)
    assert row["exposure_by_category"]["EMAIL"] == rate(0, 0)
    assert (row["prompt_id"], row["split"], row["stratum"], row["family_id"], row["detector_id"]) == (
        "unicode", "dev", "mixed", "family-unicode", "rules")


def test_complete_case_bounds_and_blocked_coverage(birthday):
    clean = example("clean", "Set June 3 as the due date.", safe=[(4, 10)], stratum="lookalike")
    records = [
        attempt(birthday[0], BIRTHDAY),
        attempt(clean[0], (4, 10, "DOB", "REDACT")),
        attempt(birthday[0], config=CONFIGS[1], error="INVALID_FINDINGS"),
        attempt(clean[0], (4, 10, "DOB", "REVIEW"), config=CONFIGS[1]),
        attempt(birthday[0], BIRTHDAY, config=CONFIGS[2]),
        attempt(clean[0], config=CONFIGS[2]),
    ]
    report = score([birthday, clean], reversed(records), {config: config.config_id for config in CONFIGS})
    common = report["common_valid_previews"]
    assert common["prompt_ids"] == ["clean"]
    assert common["excluded_prompt_ids"] == ["birthday"]
    assert common["scores"]["rules"]["residual_exposure"] == rate(0, 0)
    assert common["scores"]["rules"]["required_detail_damage"] == rate(1, 1)
    assert common["scores"]["qwen"]["required_detail_damage"] == rate(0, 1)

    laya = report["configurations"]["laya-base"]
    assert laya["valid_preview_scores"]["required_detail_damage"] == rate(0, 1)
    assert laya["full_split_bounds"] == {
        "residual_exposure": {"lower": rate(0, 1), "upper": rate(1, 1)},
        "required_detail_damage": {"lower": rate(0, 2), "upper": rate(1, 2)},
    }
    assert laya["workflow"] == {
        "valid_preview": rate(1, 2), "ready": rate(0, 2),
        "review_required": rate(1, 2), "error": rate(1, 2),
        "automatic_export": rate(0, 2), "blocked": rate(2, 2),
    }
    invalid = next(row for row in report["attempts"] if row["status"] == "ERROR")
    assert invalid["error_code"] == "INVALID_FINDINGS"
    assert invalid["exposed_spans"] is None
    assert invalid["damaged_safe_details"] is None
    rules = report["configurations"]["rules"]["valid_preview_scores"]
    assert rules["safe_only_false_positives"] == rate(1, 1)
    assert rules["required_detail_damage"] == rate(1, 2)


def test_span_rates_pool_counts_and_prompt_rates_count_cases_once(birthday):
    contacts = example("contacts", "Ada and Bea called.", sensitive=[
        (0, 3, "PERSON", "REDACT"), (8, 11, "PERSON", "REDACT")])
    report = score([birthday, contacts], [attempt(birthday[0], BIRTHDAY), attempt(contacts[0])])
    valid = report["configurations"]["rules"]["valid_preview_scores"]
    assert valid["residual_exposure"] == rate(2, 3)
    assert valid["prompt_leakage"] == rate(1, 2)
    assert valid["automatic_export_leakage"] == rate(1, 2)


def test_safe_only_requires_no_protected_labels_and_all_failure_rates_are_undefined():
    uncertain = example("uncertain", "May 12 is relevant.", sensitive=[(0, 6, "DOB", "REVIEW")])
    clean = example("clean", "Wait at the public gate.", stratum="lookalike")
    rows = [attempt(uncertain[0], (0, 6, "DOB", "REDACT")),
            attempt(clean[0], error="INVALID_FINDINGS")]
    summary = score([uncertain, clean], rows)["configurations"]["rules"]
    assert summary["valid_preview_scores"]["safe_only_false_positives"] == rate(0, 0)
    assert summary["full_split_bounds"]["residual_exposure"]["upper"] == rate(0, 0)
    summary = score([clean], [replace(rows[1], preview=None)])["configurations"]["rules"]
    assert summary["workflow"]["error"] == rate(1, 1)
    assert summary["workflow"]["valid_preview"] == rate(0, 1)
    assert summary["valid_preview_scores"]["required_detail_damage"] == rate(0, 0)


def test_selected_split_uses_only_its_labels_and_attempts(birthday):
    held_out = example("other", "Read the attached map.", split="test", stratum="lookalike")
    report = score([birthday, held_out], [attempt(birthday[0])])
    assert report["split"] == "dev"
    assert report["common_valid_previews"]["prompt_ids"] == ["birthday"]
    with pytest.raises(ContractError, match="scoring split"):
        score([birthday, held_out], [attempt(birthday[0]), attempt(held_out[0])])


@pytest.mark.parametrize("violation,message", [
    ("duplicate", "duplicate attempt"),
    ("missing", "attempt coverage"),
    ("unknown", "scoring split"),
    ("configuration", "configuration"),
    ("stale source", "stale source"),
    ("manual preview", "automatic preview"),
    ("missing preview", "automatic preview"),
    ("independent", "adjudicated"),
    ("stale annotation", "stale annotation source"),
    ("missing annotation", "annotation coverage"),
])
def test_rejects_unreliable_scoring_inputs(birthday, violation, message):
    item = attempt(birthday[0], BIRTHDAY)
    records = [item]
    examples = [deepcopy(birthday)]
    kind = "adjudicated"
    if violation == "duplicate":
        records.append(item)
    elif violation == "missing":
        records.clear()
    elif violation == "missing annotation":
        extra = example("extra", "Bring the leaflet.")
        original_row, original_label = examples[0]
        examples = [(original_row, original_label), (extra[0], deepcopy(original_label))]
        with pytest.raises(ContractError, match=message):
            score_previews({"schema_version": 1, "prompts": [original_row, extra[0]]},
                           {"schema_version": 1, "kind": "adjudicated", "policy_id": POLICY_ID,
                            "policy_revision": POLICY_REVISION,
                            "reviewer_ids": ["fixture-one", "fixture-two"], "examples": [original_label]},
                           records, configurations={CONFIGS[0]: "rules"}, split="dev")
        return
    elif violation == "unknown":
        records = [replace(item, prompt_id="other")]
    elif violation == "configuration":
        records = [attempt(birthday[0], config=replace(CONFIGS[0], revision="stale"))]
    elif violation == "stale source":
        records = [attempt({**birthday[0], "text": "Born May 13. Due June 3."})]
    elif violation == "manual preview":
        records = [replace(item, preview=replace(item.preview, removed_positions=set()))]
    elif violation == "missing preview":
        records = [replace(item, preview=None)]
    elif violation == "independent":
        kind = "independent"
    else:
        examples[0][1]["text_sha256"] = "c" * 64
    with pytest.raises(ContractError, match=message):
        score(examples, records, kind=kind)


def test_rejects_uniformly_substituted_detector_arm(birthday):
    qwen = CONFIGS[2]
    record = attempt(birthday[0], BIRTHDAY, config=qwen)
    substituted = replace(record, detection=replace(record.detection, detector_id="rules"))
    with pytest.raises(ContractError, match="attempt detector identity"):
        score([birthday], [substituted], {qwen: "qwen"})


def test_accepts_custom_configuration_id_bound_to_expected_detector(birthday):
    qwen = replace(CONFIGS[2], config_id="qwen-frozen")
    record = attempt(birthday[0], BIRTHDAY, config=qwen)
    record = replace(record, detection=replace(record.detection, detector_id="qwen"))
    report = score([birthday], [record], {qwen: "qwen"})
    assert report["attempts"][0]["detector_id"] == "qwen"
    assert report["configurations"]["qwen-frozen"]["valid_preview_scores"]["residual_exposure"] == rate(0, 1)

    with pytest.raises(ContractError, match="attempt detector identity"):
        score([birthday], [record], {qwen: "rules"})
