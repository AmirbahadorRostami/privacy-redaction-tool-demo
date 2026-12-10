"""Exercise the shared preview path with fictional inputs and local runtime stubs."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from redact import cli, pipeline
from redact.detectors import rules
from redact.policy import load_policy
from redact.scanner import MAX_INPUT_CHARS

ROOT = Path(__file__).resolve().parents[1]
POLICY = load_policy(ROOT / "config/privacy-policy-v1.0.json")
REPEATED_DATE = "😀 My birthday is May 12. The deadline is May 12."
REVISION = "preview-7"


class LayaRuntime:
    def __init__(self):
        self.starts = []

    def check_budget(self, state, questions, **limits):
        assert state["text"] == REPEATED_DATE

    def predict(self, state, questions, **limits):
        start = state["candidate"]["start"]
        self.starts.append(start)
        action = "REDACT" if start == REPEATED_DATE.index("May 12") else "KEEP"
        return {
            "answers": {"action": {"type": "choice", "choice": action}},
            "usage": {"input_tokens": 150, "state_tokens": 120, "output_tokens": 0,
                      "state_tokens_dropped": 0, "truncated": False, "truncated_questions": []},
        }


class QwenRuntime:
    def __init__(self, *findings):
        self.findings = findings
        self.inputs = []

    def predict(self, messages):
        self.inputs.append(json.loads(messages[1]["content"]))
        return {"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"findings": self.findings}),
        }}]}


def analyze(detector, text, *, runtime=None):
    config = pipeline.make_config(detector, POLICY)
    return pipeline.analyze(text, POLICY, config, detector_id=detector,
                            input_revision=REVISION, runtime=runtime)


@pytest.mark.parametrize("detector", ["rules", "laya-base", "qwen"])
def test_all_three_detectors_share_the_original_offsets_and_rendering(detector):
    runtime = {
        "rules": None,
        "laya-base": LayaRuntime(),
        "qwen": QwenRuntime({"quote": "May 12", "occurrence": 1,
                             "category": "DOB", "action": "REDACT"}),
    }[detector]
    detection, preview = analyze(detector, REPEATED_DATE, runtime=runtime)
    start = REPEATED_DATE.index("May 12")
    assert detection.detector_id == detector
    assert preview.input_revision == detection.input_revision == REVISION
    assert preview.config == detection.config
    assert preview.status == "READY"
    assert preview.rendered_text == "😀 My birthday is [DOB_1]. The deadline is May 12."
    assert preview.removed_positions == frozenset(range(start, start + 6))
    if detector == "laya-base":
        assert runtime.starts == [start, REPEATED_DATE.rindex("May 12")]
    if detector == "qwen":
        assert runtime.inputs == [{"text": REPEATED_DATE}]


def test_qwen_can_discover_an_uncued_span_without_rules_candidates():
    text = "Please sign this Ω."
    finding = {"quote": "Ω", "occurrence": 1, "category": "PERSON", "action": "REVIEW"}
    _, rule_preview = analyze("rules", text)
    detection, preview = analyze("qwen", text, runtime=QwenRuntime(finding))
    assert rule_preview.status == "READY"
    assert preview.status == "REVIEW_REQUIRED"
    assert preview.rendered_text == text
    assert preview.unresolved_ids == (detection.findings[0].finding_id,)


def test_invalid_model_finding_discards_the_entire_preview():
    finding = {"quote": "May 12", "occurrence": 1, "category": "DOB", "action": "REDACT"}
    runtime = QwenRuntime(finding, dict(finding, occurrence=3))
    detection, preview = analyze("qwen", REPEATED_DATE, runtime=runtime)
    assert detection.status == preview.status == "ERROR"
    assert detection.error_code == preview.error_code == "INVALID_RESPONSE"
    assert not detection.findings
    assert not preview.rendered_text and not preview.removed_positions


@pytest.mark.parametrize("detector", ["rules", "laya-base", "qwen"])
def test_common_character_limit_precedes_inference(detector):
    runtime = QwenRuntime() if detector == "qwen" else None
    _, preview = analyze(detector, "😀" * (MAX_INPUT_CHARS + 1), runtime=runtime)
    assert preview.status == "ERROR"
    assert preview.error_code == "INPUT_TOO_LONG"
    if runtime is not None:
        assert runtime.inputs == []


def test_qwen_accepts_input_at_exact_character_limit():
    runtime = QwenRuntime()
    text = "😀" * MAX_INPUT_CHARS
    _, preview = analyze("qwen", text, runtime=runtime)
    assert preview.status == "READY"
    assert preview.rendered_text == text
    assert runtime.inputs == [{"text": text}]


@pytest.mark.parametrize("detector", ["laya-base", "qwen"])
def test_missing_runtime_is_an_error_even_without_candidates(detector):
    _, preview = analyze(detector, "Clean text.")
    assert preview.status == "ERROR"
    assert preview.error_code == "RUNTIME_UNAVAILABLE"


@pytest.mark.parametrize("invalid", [{"input_revision": "old"}, {"detector_id": "qwen"}])
def test_invalid_adapter_record_uses_the_current_identity(monkeypatch, invalid):
    original_detect = rules.detect

    def invalid_record(*args, **kwargs):
        return replace(original_detect(*args, **kwargs), **invalid)

    monkeypatch.setattr(rules, "detect", invalid_record)
    detection, preview = analyze("rules", REPEATED_DATE)
    assert detection.detector_id == "rules"
    assert preview.input_revision == REVISION
    assert detection.status == preview.status == "ERROR"
    assert preview.error_code == "INVALID_FINDINGS"
    assert not detection.findings and not preview.rendered_text


@pytest.mark.parametrize(("occurrence", "status"), [(1, "READY"), (3, "ERROR")])
def test_smoke_output_keeps_qwen_context_separate_and_clears_it_on_error(
    monkeypatch, capsys, occurrence, status
):
    finding = {"quote": "May 12", "occurrence": occurrence, "category": "DOB", "action": "REDACT"}
    runtime = QwenRuntime(finding)
    from redact import qwen_runtime

    class LocalStub:
        def __init__(self, model, assets):
            assert (model, assets) == (Path("model.gguf"), Path("inventory.json"))

        def predict(self, messages):
            return runtime.predict(messages)

        def close(self):
            pass

    monkeypatch.setattr(qwen_runtime, "LocalQwenRuntime", LocalStub)
    exit_code = cli.main(["smoke", "--detector", "qwen", "--prompt-id", "smoke-17",
                          "--model", "model.gguf", "--assets", "inventory.json"])
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out
    result = json.loads(captured.out)
    assert result["status"] == status
    assert runtime.inputs == [{"text": result["original_text"]}]
    assert result["detector"] == "qwen" and result["prompt_id"] == "smoke-17"
    if status == "READY":
        assert exit_code == 0
        [span] = result["findings"]
        assert result["review_context"] == {span["finding_id"]: ["My birthday is May 12."]}
        assert result["proposed_text"].count("May 12") == 1
        assert "[DOB_1]" in result["proposed_text"]
    else:
        assert exit_code == 1
        assert result["error_code"] == "INVALID_RESPONSE"
        assert result["proposed_text"] is None and result["review_context"] is None
        assert not result["findings"]


def test_rules_smoke_command_runs_without_any_model_imports():
    child_code = """
import sys

class BlockModels:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'laya', 'llama_cpp', 'torch'} or fullname in {
            'redact.detectors.laya', 'redact.detectors.qwen',
            'redact.laya_runtime', 'redact.qwen_runtime',
        }:
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockModels())
from redact.cli import main

raise SystemExit(main(sys.argv[1:]))
"""
    result = subprocess.run(
        [sys.executable, "-c", child_code, "smoke", "--detector", "rules",
         "--prompt-id", "smoke-02"], cwd=ROOT, capture_output=True, text=True, check=True,
    )
    assert result.stderr == ""
    assert result.stdout
    payload = json.loads(result.stdout)
    assert payload["status"] == "READY"
    assert "maya@example.com" in payload["original_text"]
    assert "[EMAIL_1]" in payload["proposed_text"]
    [span] = payload["findings"]
    assert payload["original_text"][span["start"]:span["end"]] == "maya@example.com"


def test_unknown_smoke_id_is_rejected_without_echoing_it(capsys):
    exit_code = cli.main(["smoke", "--detector", "rules", "--prompt-id", "fictional-sentinel"])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert captured.err == "Invalid smoke prompt ID\n"


@pytest.mark.parametrize(
    ("option", "expected_device", "config_id"),
    [([], "mps", "laya-base"), (["--device", "mps"], "mps", "laya-base"),
     (["--device", "cpu"], "cpu", "laya-base-cpu")],
)
def test_laya_smoke_device_has_a_distinct_configuration(
    monkeypatch, capsys, option, expected_device, config_id
):
    from redact import laya_runtime

    def local_runtime(model, assets, *, device):
        assert device == expected_device
        return object()

    monkeypatch.setattr(laya_runtime, "LocalLayaRuntime", local_runtime)
    exit_code = cli.main(["smoke", "--detector", "laya-base", "--prompt-id", "smoke-10",
                          "--model", "local-model", "--assets", "inventory.json", *option])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert not captured.err
    result = json.loads(captured.out)
    assert result["status"] == "READY" and not result["findings"]
    assert result["config"]["config_id"] == config_id


@pytest.mark.parametrize("detector", ["rules", "qwen"])
def test_smoke_device_flag_requires_laya(capsys, detector):
    exit_code = cli.main(["smoke", "--detector", detector, "--prompt-id", "smoke-10",
                          "--device", "cpu"])
    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert captured.err == "--device is available only for laya-base\n"
