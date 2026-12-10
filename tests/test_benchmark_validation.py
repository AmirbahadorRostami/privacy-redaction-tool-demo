from copy import deepcopy
from hashlib import sha256
import json

import pytest

from redact import benchmark_validation as benchmark
from redact.contracts import ContractError


POLICY = "privacy-policy-v1.0"
REVISION = "a" * 64


def prompt(identifier, body, **changes):
    return {
        "prompt_id": identifier,
        "family_id": f"family-{identifier}",
        "source_group_id": f"source-{identifier}",
        "text": body,
        "task_instruction": "Summarize the key detail.",
        "policy_id": POLICY,
        "policy_revision": REVISION,
        "split": "dev",
        "stratum": "sensitive",
        **changes,
    }


def manifest(*prompts):
    return {"schema_version": 1, "prompts": list(prompts)}


def test_groups_related_prompts_before_split_assignment():
    rows = [
        prompt("a", "A repair needs special tools."),
        prompt("b", "Tomorrow is a local holiday.", family_id="family-a"),
        prompt("c", "Meet near the library.", related_prompt_ids=["b"], template_ids=["meeting"]),
        prompt("d", "Review the uploaded map.", template_ids=["meeting"], source_group_id="map-source"),
        prompt("e", "Find the river crossing.", source_group_id="map-source", source_text_sha256="1" * 64),
        prompt("f", "The park opens early.", source_text_sha256="1" * 64),
        prompt("g", "The forecast shows snow."),
    ]
    for row in rows:
        del row["split"]

    assert benchmark.group_prompts(manifest(*rows)) == [["a", "b", "c", "d", "e", "f"], ["g"]]
    assert benchmark.group_prompts(manifest(*reversed(rows))) == [["a", "b", "c", "d", "e", "f"], ["g"]]


def test_groups_exact_normalized_and_near_duplicate_passages_under_different_tasks():
    passage = "The community center will open the west gate before the evening workshop begins."
    first_task = "Summarize."
    second_task = "What time does the venue open?"
    rows = manifest(
        prompt("a", first_task + "\n\n" + passage, task_instruction=first_task),
        prompt("b", second_task + "\n\n" + passage.replace("west", "main"), task_instruction=second_task),
        prompt("c", passage.upper().replace(" ", "  ")),
        prompt("d", "The booking needs a refundable deposit."),
    )
    assert benchmark.group_prompts(rows) == [["a", "b", "c"], ["d"]]
    rows["prompts"][1]["split"] = "test"
    with pytest.raises(ContractError, match="cross-split group"):
        benchmark.validate_benchmark(rows)


@pytest.mark.parametrize("link", ["family_id", "source_group_id", "template_ids",
                                  "related_prompt_ids", "source_text_sha256", "exact"])
def test_rejects_cross_split_links_including_optional_training(link):
    a = prompt("a", "Confirm the ferry booking for Thursday.")
    b = prompt("b", "The technician will repair the heating.", split="train")
    if link == "related_prompt_ids":
        b[link] = ["a"]
    elif link == "template_ids":
        a[link] = b[link] = ["booking"]
    elif link == "source_text_sha256":
        a[link] = b[link] = "b" * 64
    elif link == "exact":
        b["text"] = a["text"]
    else:
        b[link] = a[link]
    with pytest.raises(ContractError, match="cross-split group"):
        benchmark.validate_benchmark(manifest(a, b))


def test_reports_family_split_stratum_and_group_counts():
    rows = manifest(
        prompt("a", "A small donation helps.", family_id="one", stratum="lookalike"),
        prompt("b", "Please read the weather bulletin.", family_id="one", stratum="lookalike"),
        prompt("c", "Send the spare key to the tenant.", split="test", stratum="mixed"),
    )
    result = benchmark.validate_benchmark(rows)
    assert result == {
        "prompts": 3,
        "groups": 2,
        "families": 2,
        "by_family": {"family-c": 1, "one": 2},
        "by_split": {"dev": 2, "test": 1},
        "by_stratum": {"lookalike": 2, "mixed": 1},
        "by_split_and_stratum": {"dev": {"lookalike": 2}, "test": {"mixed": 1}},
        "families_by_split_and_stratum": {"dev": {"lookalike": 1}, "test": {"mixed": 1}},
    }


@pytest.mark.parametrize("mutation,error", [
    ({"split": "upstream"}, "split"),
    ({"stratum": []}, "stratum"),
    ({"policy_revision": "wrong"}, "policy revision"),
    ({"template_ids": ["repeat", "repeat"]}, "duplicate template ID"),
    ({"related_prompt_ids": ["missing"]}, "unknown related prompt"),
    ({"related_prompt_ids": ["a"]}, "self link"),
    ({"text": "\ud800"}, "prompt text"),
    ({"labels": []}, "prompt fields"),
])
def test_rejects_malformed_curation_record(mutation, error):
    a = prompt("a", "Send help at noon.", **mutation)
    with pytest.raises(ContractError, match=error):
        benchmark.validate_benchmark(manifest(a))


def test_validates_unique_prompt_ids_and_requires_split_for_validation():
    a = prompt("a", "Copy the reference number.")
    with pytest.raises(ContractError, match="duplicate prompt ID"):
        benchmark.validate_benchmark(manifest(a, deepcopy(a)))
    del a["split"]
    assert benchmark.group_prompts(manifest(a)) == [["a"]]
    with pytest.raises(ContractError, match="split"):
        benchmark.validate_benchmark(manifest(a))


def test_rejects_one_family_assigned_to_multiple_strata():
    a = prompt("a", "The file contains public venue details.")
    b = prompt("b", "Check the storm forecast.", family_id="family-a", stratum="mixed")
    with pytest.raises(ContractError, match="family stratum"):
        benchmark.validate_benchmark(manifest(a, b))


def annotation(row, *, kind="independent"):
    text = row["text"]
    start = text.index("Ada")
    due = text.index("June 3")
    result = {
        "schema_version": 1, "kind": kind, "policy_id": POLICY, "policy_revision": REVISION,
        "examples": [{
            "prompt_id": row["prompt_id"], "text_sha256": sha256(text.encode()).hexdigest(),
            "task_instruction_sha256": sha256(row["task_instruction"].encode()).hexdigest(),
            "reviewed": True,
            "spans": [{"start": start, "end": start + 3, "quote": "Ada", "category": "PERSON", "action": "REDACT"}],
            "safe_details": [{"start": due, "end": due + 6, "quote": "June 3", "rationale": "The repair deadline."}],
        }],
    }
    if kind == "independent":
        result["reviewer_id"] = "reviewer-one"
    else:
        result["reviewer_ids"] = ["reviewer-one", "reviewer-two"]
        result["examples"][0]["rationale"] = "The name is private and the deadline is task-essential."
    return result


@pytest.fixture
def labeled():
    row = prompt("a", "🧪 Ada met Ada. The deadline is June 3.")
    return manifest(row), annotation(row)


def test_reports_categories_and_accepts_explicit_second_unicode_occurrence(labeled):
    prompts, annotations = labeled
    span = annotations["examples"][0]["spans"][0]
    span["start"] = 10
    span["end"] = 13
    result = benchmark.validate_annotations(prompts, annotations)
    assert result["examples"] == 1
    assert result["reviewer_id"] == "reviewer-one"
    assert result["by_category"] == {"PERSON": 1, "EMAIL": 0, "PHONE": 0, "HOME_ADDRESS": 0, "DOB": 0}
    assert result["by_split_and_category"]["dev"]["PERSON"] == 1
    assert result["safe_details"] == 1


@pytest.mark.parametrize("field,value,error", [
    ("prompt_id", "unknown", "unknown annotation prompt"),
    ("text_sha256", "b" * 64, "stale annotation source"),
    ("reviewed", False, "reviewed annotation"),
    ("reviewed", 1, "reviewed annotation"),
    ("spans", {}, "annotation spans"),
])
def test_rejects_invalid_or_unreviewed_example(labeled, field, value, error):
    prompts, annotations = labeled
    annotations["examples"][0][field] = value
    with pytest.raises(ContractError, match=error):
        benchmark.validate_annotations(prompts, annotations)


@pytest.mark.parametrize("field,value,error", [
    ("start", True, "span bounds"), ("end", 100, "span bounds"), ("quote", "ada", "span evidence"),
    ("action", "ALLOW", "annotation action"), ("category", "ID", "annotation category"),
])
def test_rejects_invalid_annotation_span(labeled, field, value, error):
    prompts, annotations = labeled
    annotations["examples"][0]["spans"][0][field] = value
    with pytest.raises(ContractError, match=error):
        benchmark.validate_annotations(prompts, annotations)


def test_label_bundle_requires_matching_policy_revision(labeled):
    prompts, annotations = labeled
    annotations["policy_revision"] = "c" * 64
    with pytest.raises(ContractError, match="annotation policy mismatch"):
        benchmark.validate_annotations(prompts, annotations)


def test_rejects_duplicate_examples_and_spans(labeled):
    prompts, annotations = labeled
    example = annotations["examples"][0]
    example["spans"].append({**example["spans"][0], "action": "KEEP"})
    with pytest.raises(ContractError, match="duplicate annotation span"):
        benchmark.validate_annotations(prompts, annotations)
    example["spans"].pop()
    annotations["examples"].append(deepcopy(example))
    with pytest.raises(ContractError, match="duplicate annotation prompt"):
        benchmark.validate_annotations(prompts, annotations)


@pytest.mark.parametrize("action", ["REDACT", "REVIEW", "KEEP"])
def test_safe_detail_may_overlap_only_keep(action, labeled):
    prompts, annotations = labeled
    example = annotations["examples"][0]
    example["spans"][0]["action"] = action
    example["safe_details"] = [{"start": 2, "end": 5, "quote": "Ada", "rationale": "Needed."}]
    if action == "KEEP":
        assert benchmark.validate_annotations(prompts, annotations)["safe_details"] == 1
    else:
        with pytest.raises(ContractError, match="safe detail overlaps protected span"):
            benchmark.validate_annotations(prompts, annotations)


def test_safe_detail_requires_exact_bounds_and_rationale(labeled):
    prompts, annotations = labeled
    fact = annotations["examples"][0]["safe_details"][0]
    fact["rationale"] = " "
    with pytest.raises(ContractError, match="safe-detail rationale"):
        benchmark.validate_annotations(prompts, annotations)
    fact["rationale"] = "Used to schedule the repair."
    fact["quote"] = "june 3"
    with pytest.raises(ContractError, match="span evidence"):
        benchmark.validate_annotations(prompts, annotations)


def test_accepts_partial_batches_and_an_explicitly_reviewed_clean_prompt(labeled):
    prompts, annotations = labeled
    prompts["prompts"].append(prompt("b", "Public venue details are posted."))
    annotations["examples"][0]["spans"] = []
    annotations["examples"][0]["safe_details"] = []
    result = benchmark.validate_annotations(prompts, annotations)
    assert result["examples"] == 1
    assert result["safe_details"] == 0
    assert sum(result["by_category"].values()) == 0


def test_adjudicated_bundle_requires_two_distinct_reviewers_and_a_decision_reason(labeled):
    prompts, _ = labeled
    labels = annotation(prompts["prompts"][0], kind="adjudicated")
    assert benchmark.validate_annotations(prompts, labels)["kind"] == "adjudicated"
    labels["reviewer_ids"] = ["reviewer-one", "reviewer-one"]
    with pytest.raises(ContractError, match="duplicate reviewer ID"):
        benchmark.validate_annotations(prompts, labels)
    labels["reviewer_ids"][1] = "reviewer-two"
    labels["examples"][0]["rationale"] = ""
    with pytest.raises(ContractError, match="adjudication rationale"):
        benchmark.validate_annotations(prompts, labels)


def write_json(path, document):
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return str(path)


def test_exports_detector_inputs_without_annotations_or_curation_fields(tmp_path, labeled, capsys):
    prompts, annotations = labeled
    prompts["prompts"][0].update(template_ids=["template-a"], source_text_sha256="c" * 64)
    prompts["prompts"].append(prompt("b", "The building map is posted.", split="test"))
    path = write_json(tmp_path / "curation.json", prompts)
    write_json(tmp_path / "adjudicated.json", annotations)
    output = tmp_path / "dev-inputs.jsonl"
    args = ["export-inputs", "--prompts", path, "--split", "dev", "--output", str(output)]
    assert benchmark.main(args) == 0
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == [{k: v for k, v in prompts["prompts"][0].items()
                     if k not in ("template_ids", "source_text_sha256")}]
    assert json.loads(capsys.readouterr().out) == {"prompts": 1}
    assert benchmark.main(args) == 1
    output_after_retry = [json.loads(line) for line in output.read_text().splitlines()]
    assert output_after_retry == rows


def test_exports_independent_and_adjudicated_files_separately(tmp_path, labeled):
    prompts, independent = labeled
    another = prompt("b", "I met Ada today. The deadline is June 3.", split="test")
    prompts["prompts"].append(another)
    independent["examples"].extend(annotation(another)["examples"])
    adjudicated = annotation(prompts["prompts"][0], kind="adjudicated")
    prompt_path = write_json(tmp_path / "curation.json", prompts)
    for kind, bundle in (("independent", independent), ("adjudicated", adjudicated)):
        label_path = write_json(tmp_path / f"{kind}-draft.json", bundle)
        output = tmp_path / f"{kind}-dev.json"
        assert benchmark.main(["export-labels", "--prompts", prompt_path, "--labels", label_path,
                               "--split", "dev", "--output", str(output)]) == 0
        result = json.loads(output.read_text())
        assert result["kind"] == kind
        assert [e["prompt_id"] for e in result["examples"]] == ["a"]
        assert result["examples"][0]["safe_details"][0]["rationale"] == "The repair deadline."


def test_template_is_split_scoped_unreviewed_and_has_no_gold(tmp_path, labeled):
    prompts, _ = labeled
    prompts["prompts"].append(prompt("test-row", "The station closes at noon.", split="test"))
    prompt_path = write_json(tmp_path / "curation.json", prompts)
    output = tmp_path / "template.json"
    assert benchmark.main(["annotation-template", "--prompts", prompt_path, "--split", "dev",
                           "--reviewer", "reviewer-one", "--output", str(output)]) == 0
    draft = json.loads(output.read_text())
    assert draft["kind"] == "independent" and draft["reviewer_id"] == "reviewer-one"
    assert draft["policy_revision"] == REVISION
    assert draft["examples"] == [{
        "prompt_id": "a", "text_sha256": sha256(prompts["prompts"][0]["text"].encode()).hexdigest(),
        "task_instruction_sha256": sha256(prompts["prompts"][0]["task_instruction"].encode()).hexdigest(),
        "reviewed": False, "spans": [], "safe_details": [],
    }]
    with pytest.raises(ContractError, match="reviewed annotation"):
        benchmark.validate_annotations(prompts, draft)


def test_cli_validates_before_export_and_prints_sanitized_errors(tmp_path, capsys):
    rows = manifest(prompt("a", "UNIQUE SECRET SENTINEL", source_group_id="shared"),
                    prompt("b", "A different public announcement.", source_group_id="shared", split="test"))
    path = write_json(tmp_path / "curation.json", rows)
    output = tmp_path / "inputs.jsonl"
    args = ["export-inputs", "--prompts", path, "--split", "dev", "--output", str(output)]
    assert benchmark.main(args) == 1
    result = capsys.readouterr()
    assert "cross-split group" in result.err and "UNIQUE SECRET SENTINEL" not in result.err
    assert not output.exists()
    (tmp_path / "curation.json").write_text('{"schema_version":1,"schema_version":1,"prompts":[]}')
    assert benchmark.main(args) == 1
    assert "Invalid benchmark JSON" in capsys.readouterr().err
    assert not output.exists()


def test_cli_can_validate_without_labels_and_report_each_supplied_bundle_separately(tmp_path, labeled, capsys):
    prompts, labels = labeled
    prompt_path = write_json(tmp_path / "curation.json", prompts)
    args = ["validate", "--prompts", prompt_path]
    assert benchmark.main(args) == 0
    assert "annotations" not in json.loads(capsys.readouterr().out)
    label_path = write_json(tmp_path / "independent.json", labels)
    final_path = write_json(tmp_path / "adjudicated.json", annotation(prompts["prompts"][0], kind="adjudicated"))
    assert benchmark.main([*args, "--labels", label_path, "--labels", final_path]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [entry["kind"] for entry in report["annotations"]] == ["independent", "adjudicated"]
    assert [entry["by_category"]["PERSON"] for entry in report["annotations"]] == [1, 1]


def test_cli_groups_pre_split_candidates(tmp_path, capsys):
    rows = manifest(prompt("a", "Confirm the booking."), prompt("b", "Summarize the route.", family_id="family-a"))
    for row in rows["prompts"]:
        del row["split"]
    path = write_json(tmp_path / "curation.json", rows)
    assert benchmark.main(["groups", "--prompts", path]) == 0
    assert json.loads(capsys.readouterr().out) == {"groups": [["a", "b"]]}


def test_annotation_is_stale_when_only_task_instruction_changes(labeled):
    prompts, labels = labeled
    prompts["prompts"][0]["task_instruction"] = "Describe the building layout."
    with pytest.raises(ContractError, match="stale annotation task instruction"):
        benchmark.validate_annotations(prompts, labels)


@pytest.mark.parametrize("start,end", [(2, 5), (4, 7)])
def test_adjudication_rejects_exact_and_partial_overlaps_with_conflicting_actions(labeled, start, end):
    prompts, _ = labeled
    row = prompts["prompts"][0]
    labels = annotation(row, kind="adjudicated")
    labels["examples"][0]["spans"].append(dict(
        start=start, end=end, quote=row["text"][start:end], category="PHONE", action="KEEP",
    ))
    with pytest.raises(ContractError, match="conflicting adjudicated spans"):
        benchmark.validate_annotations(prompts, labels)


def test_adjudication_allows_same_action_overlap_and_touching_spans(labeled):
    prompts, _ = labeled
    row = prompts["prompts"][0]
    labels = annotation(row, kind="adjudicated")
    labels["examples"][0]["spans"].extend([
        dict(start=3, end=5, quote=row["text"][3:5], category="PHONE", action="REDACT"),
        dict(start=5, end=7, quote=row["text"][5:7], category="PERSON", action="KEEP"),
    ])
    assert benchmark.validate_annotations(prompts, labels)["examples"] == 1
