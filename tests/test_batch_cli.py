"""Batch and archive tests with fictional input-only benchmark exports."""
from hashlib import sha256
import json
from pathlib import Path

from redact.cli import main

ROOT = Path(__file__).parents[1]
POLICY = ROOT / "config/privacy-policy-v1.0.json"


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(run_dir):
    return [json.loads(line) for line in (run_dir / "attempts.jsonl").read_text().splitlines()]


def request(tmp_path, *, split="dev", rows=None, detectors=None):
    config = write_json(tmp_path / "config.json", {
        "schema_version": 1,
        "policy": str(POLICY),
        "power_settings": "fixture",
        "attempt_timeout_seconds": 5,
        "load_timeout_seconds": 10,
        "detectors": detectors if detectors is not None else [{"id": "rules"}],
    })
    prompt = {
        "prompt_id": "fiction-01", "family_id": "family-01", "source_group_id": "source-01",
        "stratum": "sensitive", "split": split, "policy_id": "privacy-policy-v1.0",
        "policy_revision": sha256(POLICY.read_bytes()).hexdigest(),
        "task_instruction": "Summarize this.",
        "text": "Summarize this. My personal email is maya@example.invalid. Deadline June 3.",
    }
    inputs = tmp_path / "inputs.jsonl"
    inputs.write_text("".join(json.dumps({**prompt, **row}) + "\n" for row in (rows or [{}])),
                      encoding="utf-8")
    run_dir = tmp_path / "runs" / "fixture"
    args = ["--split", split, "--config", str(config), "--inputs", str(inputs),
            "--run-dir", str(run_dir)]
    return args, run_dir


def test_evaluate_archives_automatic_previews_and_errors(tmp_path, capsys):
    args, run_dir = request(tmp_path, rows=[
        {}, {"prompt_id": "fiction-02", "text": "x" * 1201},
    ])
    assert main(["evaluate", *args]) == 0
    output = capsys.readouterr()
    assert "maya@example.invalid" not in output.out + output.err
    manifest = read_json(run_dir / "manifest.json")
    assert (manifest["status"], manifest["expected_attempts"], manifest["attempt_count"]) == (
        "COMPLETE", 2, 2,
    )
    assert manifest["attempts_sha256"] == sha256((run_dir / "attempts.jsonl").read_bytes()).hexdigest()
    good, error = records(run_dir)
    assert good["preview"]["status"] == "READY"
    assert "maya@example.invalid" not in good["preview"]["rendered_text"]
    assert "Deadline June 3" in good["preview"]["rendered_text"]
    assert len(good["preview"]["removed_positions"]) == len("maya@example.invalid")
    assert error["detection"]["error_code"] == "INPUT_TOO_LONG"
    assert error["preview"] is None
    assert main(["archive", "--run-dir", str(run_dir)]) == 0
    assert main(["evaluate", *args]) == 2
    assert len(records(run_dir)) == 2


def test_evaluate_rejects_duplicates_and_annotation_fields_before_writing(tmp_path):
    args, run_dir = request(tmp_path, rows=[{}, {}])
    assert main(["evaluate", *args]) == 2
    assert not run_dir.exists()
    args, run_dir = request(tmp_path, rows=[{"spans": []}])
    assert main(["evaluate", *args]) == 2
    assert not run_dir.exists()


def test_timing_uses_fixed_subset_and_three_warm_repetitions(tmp_path, monkeypatch):
    from redact.batch_worker import DetectorWorker
    from redact.smoke import load_inputs

    args, run_dir = request(tmp_path, rows=[{}, {"prompt_id": "fiction-02"}])
    subset = write_json(tmp_path / "subset.json", {"schema_version": 1, "prompt_ids": ["fiction-02"]})
    warmup = next(prompt["text"] for prompt in load_inputs(ROOT / "data/smoke/inputs.json")
                  if prompt["prompt_id"] == "smoke-02")
    dispatched_warmups = []
    run_attempt = DetectorWorker.attempt

    def observe_attempt(worker, revision, text, timeout):
        if revision == "batch-warmup":
            dispatched_warmups.append(text)
        return run_attempt(worker, revision, text, timeout)

    monkeypatch.setattr(DetectorWorker, "attempt", observe_attempt)
    assert main(["timing", *args, "--subset", str(subset)]) == 0
    assert dispatched_warmups == [warmup]
    manifest = read_json(run_dir / "manifest.json")
    assert manifest["mode"] == "timing"
    assert manifest["initial_loads"][0]["wall_ms"] >= 0
    assert manifest["warmups"][0]["status"] in ("READY", "REVIEW_REQUIRED")
    assert manifest["display_context_included"] is False
    attempts = records(run_dir)
    assert [(r["prompt_id"], r["repetition"]) for r in attempts] == [
        ("fiction-02", 1), ("fiction-02", 2), ("fiction-02", 3),
    ]
    assert all(r["wall_ms"] >= 0 and "preview" not in r for r in attempts)
    assert main(["archive", "--run-dir", str(run_dir)]) == 0
    with (run_dir / "attempts.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("{}\n")
    assert main(["archive", "--run-dir", str(run_dir)]) == 2


def test_timing_rotates_detector_order_and_retains_failed_loads(tmp_path):
    args, run_dir = request(tmp_path, detectors=[
        {"id": "rules"},
        {"id": "laya-base", "model": "missing-laya", "assets": "missing-laya.json"},
        {"id": "qwen", "model": "missing-qwen.gguf", "assets": "missing-qwen.json"},
    ])
    subset = write_json(tmp_path / "subset.json", {"schema_version": 1, "prompt_ids": ["fiction-01"]})
    assert main(["timing", *args, "--subset", str(subset)]) == 0
    manifest = read_json(run_dir / "manifest.json")
    assert manifest["configurations"]["laya-base"]["max_len"] == 4096
    assert manifest["configurations"]["qwen"]["output_tokens"] == 512
    assert [load["error_code"] for load in manifest["initial_loads"]] == [
        None, "RUNTIME_UNAVAILABLE", "RUNTIME_UNAVAILABLE",
    ]
    attempts = records(run_dir)
    assert [row["config_id"] for row in attempts] == [
        "rules", "laya-base", "qwen", "laya-base", "qwen", "rules", "qwen", "rules", "laya-base",
    ]
    for row in attempts:
        if row["config_id"] != "rules":
            assert (row["status"], row["error_code"], row["wall_ms"]) == (
                "ERROR", "RUNTIME_UNAVAILABLE", None,
            )


def test_interruption_keeps_finished_rows_and_cannot_feed_scoring(tmp_path, monkeypatch):
    import pytest
    from redact.batch import DetectorWorker
    from redact.batch_archive import load_quality_records
    from redact.contracts import ContractError

    args, run_dir = request(tmp_path, rows=[{}, {"prompt_id": "fiction-02"}])
    run_attempt = DetectorWorker.attempt

    def interrupt(worker, revision, text, timeout):
        if revision == "fiction-02":
            raise KeyboardInterrupt
        return run_attempt(worker, revision, text, timeout)

    monkeypatch.setattr(DetectorWorker, "attempt", interrupt)
    assert main(["evaluate", *args]) == 130
    manifest = read_json(run_dir / "manifest.json")
    assert (manifest["status"], manifest["attempt_count"]) == ("INCOMPLETE", 1)
    assert manifest["finished_at"]
    assert len(records(run_dir)) == 1
    assert main(["archive", "--run-dir", str(run_dir)]) == 1
    with pytest.raises(ContractError, match="complete quality archive"):
        load_quality_records(run_dir)


def test_scoring_round_trip_reuses_shared_records(tmp_path):
    from redact.batch_archive import load_quality_records
    from redact.evaluate import score_previews

    args, run_dir = request(tmp_path)
    assert main(["evaluate", *args]) == 0
    manifest, attempts = load_quality_records(run_dir)
    assert manifest["config_sha256"] == sha256((tmp_path / "config.json").read_bytes()).hexdigest()
    row = json.loads((tmp_path / "inputs.jsonl").read_text())
    example = {
        "prompt_id": row["prompt_id"],
        "text_sha256": sha256(row["text"].encode()).hexdigest(),
        "task_instruction_sha256": sha256(row["task_instruction"].encode()).hexdigest(),
        "spans": [], "safe_details": [], "reviewed": True,
    }
    # A13 validates all annotation metadata. Use a round-tripped contract record
    # from the archive and a fictional adjudication for the existing scorer.
    example["rationale"] = "Fictional fixture."
    bundle = {
        "schema_version": 1, "kind": "adjudicated", "policy_id": row["policy_id"],
        "policy_revision": row["policy_revision"], "examples": [example],
        "reviewer_ids": ["fixture-a", "fixture-b"],
    }
    score = score_previews({"schema_version": 1, "prompts": [row]}, bundle, attempts,
                           configurations={attempts[0].detection.config: "rules"}, split="dev")
    assert score["common_valid_previews"]["prompt_count"] == 1


def test_interruption_during_write_retains_only_complete_attempts(tmp_path, monkeypatch):
    from redact.batch_archive import ArchiveWriter

    args, run_dir = request(tmp_path, rows=[{}, {"prompt_id": "fiction-02"}])
    append = ArchiveWriter.append

    def interrupt(writer, payload):
        if payload["prompt_id"] == "fiction-02":
            writer.stream.write(b'{"run_id":')
            raise KeyboardInterrupt
        append(writer, payload)

    monkeypatch.setattr(ArchiveWriter, "append", interrupt)
    assert main(["evaluate", *args]) == 130
    assert main(["archive", "--run-dir", str(run_dir)]) == 1
    assert [row["prompt_id"] for row in records(run_dir)] == ["fiction-01"]


def test_archive_verifies_timing_status_even_with_matching_hash(tmp_path):
    args, run_dir = request(tmp_path)
    subset = write_json(tmp_path / "subset.json", {"schema_version": 1, "prompt_ids": ["fiction-01"]})
    assert main(["timing", *args, "--subset", str(subset)]) == 0
    attempts = records(run_dir)
    attempts[0]["status"] = "UNEXPECTED"
    raw = "".join(json.dumps(row) + "\n" for row in attempts).encode()
    (run_dir / "attempts.jsonl").write_bytes(raw)
    manifest = read_json(run_dir / "manifest.json")
    manifest["attempts_sha256"] = sha256(raw).hexdigest()
    write_json(run_dir / "manifest.json", manifest)
    assert main(["archive", "--run-dir", str(run_dir)]) == 2


def test_archive_rejects_missing_and_invalid_manifest_fingerprints(tmp_path):
    args, run_dir = request(tmp_path, detectors=[
        {"id": "rules"},
        {"id": "laya-base", "model": "missing-laya", "assets": "missing-laya.json"},
    ])
    assert main(["evaluate", *args]) == 0
    path = run_dir / "manifest.json"
    original = path.read_bytes()
    for field in ("config_sha256", "inputs_sha256", "subset_sha256"):
        manifest = json.loads(original)
        del manifest[field]
        write_json(path, manifest)
        assert main(["archive", "--run-dir", str(run_dir)]) == 2

    manifest = json.loads(original)
    manifest["configurations"]["laya-base"]["asset_sha256"] = {"model": "invalid"}
    write_json(path, manifest)
    assert main(["archive", "--run-dir", str(run_dir)]) == 2


def test_failed_warmup_is_not_measured_as_warm_timing(tmp_path, monkeypatch):
    from redact.batch_worker import DetectorWorker
    from redact.contracts import validate
    from redact.render import preview

    args, run_dir = request(tmp_path)
    subset = write_json(tmp_path / "subset.json", {"schema_version": 1, "prompt_ids": ["fiction-01"]})
    calls = []

    def attempt(worker, revision, text, timeout):
        calls.append(revision)
        detection = worker.error(revision, text, "TOKEN_LIMIT")
        config = detection.config
        checked = validate(text, detection, input_revision=revision, config=config)
        result = preview(text, checked, input_revision=revision, config=config)
        return detection, result, 0.2, 2000

    monkeypatch.setattr(DetectorWorker, "attempt", attempt)
    assert main(["timing", *args, "--subset", str(subset)]) == 0
    assert calls == ["batch-warmup"]
    assert read_json(run_dir / "manifest.json")["warmups"][0]["error_code"] == "TOKEN_LIMIT"
    assert [(row["status"], row["error_code"], row["wall_ms"]) for row in records(run_dir)] == [
        ("ERROR", "TOKEN_LIMIT", None),
    ] * 3


def test_archive_requires_valid_software_fingerprints(tmp_path):
    args, run_dir = request(tmp_path)
    assert main(["evaluate", *args]) == 0
    path = run_dir / "manifest.json"
    original = path.read_bytes()

    missing = json.loads(original)
    del missing["software"]
    write_json(path, missing)
    assert main(["archive", "--run-dir", str(run_dir)]) == 2

    for field, invalid in (
        ("source_sha256", {"cli.py": "invalid"}),
        ("lockfile_sha256", "invalid"),
        ("git_revision", "invalid"),
    ):
        manifest = json.loads(original)
        manifest["software"][field] = invalid
        write_json(path, manifest)
        assert main(["archive", "--run-dir", str(run_dir)]) == 2

    installed = json.loads(original)
    installed["software"].update(git_revision=None, lockfile_sha256=None)
    write_json(path, installed)
    assert main(["archive", "--run-dir", str(run_dir)]) == 0
