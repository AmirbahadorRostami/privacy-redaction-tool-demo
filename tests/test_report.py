"""Known-answer A16 reports from high-level fictional archive contracts."""
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from xml.etree import ElementTree as ET

import pytest

from redact.batch_archive import ArchiveWriter, quality_payload, schedules
from redact.cli import main
from redact.contracts import Detection, Finding, RunRecord, validate
from redact.render import preview
from test_evaluate import CONFIGS, POLICY_ID, POLICY_REVISION, digest, example


def _json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def _csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture
def archives(tmp_path):
    one = (0, 3, "PERSON", "REDACT")
    two = (8, 11, "PERSON", "REDACT")
    safe = (12, 19, "DOB", "REDACT")
    fixtures = [
        example("one", "Ada signed the fictional note.", sensitive=[one]),
        example("two", "Ava and Bea attended a fictional lesson.", sensitive=[one, two]),
        example("three", "Zoe: due on June 30.", sensitive=[one], safe=[safe[:2]]),
        example("four", "Ria kept a fictional journal.", sensitive=[one]),
    ]
    rows, labels = zip(*fixtures)
    rows[1].update(family_id=rows[0]["family_id"], source_group_id=rows[0]["source_group_id"])
    rows = {row["prompt_id"]: row for row in rows}
    inputs = tmp_path / "inputs.jsonl"
    inputs.write_bytes("".join(json.dumps(row) + "\n" for row in rows.values()).encode())
    annotations = _json(tmp_path / "labels.json", {
        "schema_version": 1, "kind": "adjudicated", "policy_id": POLICY_ID,
        "policy_revision": POLICY_REVISION, "examples": labels,
        "reviewer_ids": ["fiction-one", "fiction-two"],
    })
    configs = {config.config_id: config for config in CONFIGS}
    order = list(configs)
    base = {
        "schema_version": 1, "split": "dev", "status": "RUNNING",
        "config_sha256": "b" * 64, "inputs_sha256": sha256(inputs.read_bytes()).hexdigest(),
        "software": {"git_revision": None, "source_sha256": {"fiction.py": "c" * 64},
                     "lockfile_sha256": None},
        "configurations": {
            name: {"config": asdict(config), "detector_id": name,
                   "asset_sha256": {"fixture": "d" * 64} if name != "rules" else {},
                   "asset_inventory_sha256": "e" * 64 if name != "rules" else None}
            for name, config in configs.items()
        },
        "detector_order": order, "initial_loads": [], "warmups": [],
        "attempt_timeout_seconds": 5, "load_timeout_seconds": 10,
        "display_context_included": False, "power_settings": "fiction",
        "platform": {"system": "fixture"},
    }
    choices = {
        ("rules", "one"): [one], ("rules", "two"): [one, two], ("rules", "three"): [safe],
        ("laya-base", "three"): [one, (*safe[:3], "REVIEW")],
        ("qwen", "one"): [one],
    }
    run = tmp_path / "quality"
    keys = list(schedules("evaluate", order, sorted(rows)))
    with ArchiveWriter(run, {**base, "run_id": run.name, "mode": "evaluate", "subset_sha256": None,
                             "prompt_ids": sorted(rows), "expected_attempts": len(keys)}) as archive:
        for name, prompt_id, _ in keys:
            text = rows[prompt_id]["text"]
            config = configs[name]
            error = "INVALID_FINDINGS" if (name, prompt_id) == ("qwen", "four") else None
            findings = [Finding(str(i), *span, "fixture")
                        for i, span in enumerate(choices.get((name, prompt_id), []))]
            detection = Detection(name, config, prompt_id, digest(text),
                                  "ERROR" if error else "COMPLETE", findings, error)
            checked = validate(text, detection, input_revision=prompt_id, config=config)
            result = None if error else preview(text, checked, input_revision=prompt_id, config=config)
            archive.append(quality_payload(RunRecord(run.name, prompt_id, detection, result), 2, 100))
    timing = tmp_path / "timing"
    keys = list(schedules("timing", order, ["three"]))
    timing_loads = [{"config_id": "rules", "wall_ms": 7, "peak_rss_bytes": 100, "error_code": None}]
    with ArchiveWriter(timing, {**base, "run_id": timing.name, "mode": "timing", "subset_sha256": "f" * 64,
                                "prompt_ids": ["three"], "expected_attempts": len(keys),
                                "initial_loads": timing_loads}) as archive:
        for name, prompt_id, repetition in keys:
            error = {"rules": None, "laya-base": "LOAD_TIMEOUT", "qwen": "TIMEOUT"}[name]
            archive.append({
                "run_id": timing.name, "config_id": name, "prompt_id": prompt_id,
                "repetition": repetition, "wall_ms": None if name == "laya-base" else repetition * 10,
                "peak_rss_bytes": 100, "status": "ERROR" if error else "READY", "error_code": error,
            })
    return run, timing, inputs, annotations


def _args(archives, output, *, timing=True):
    run, timed, inputs, annotations = archives
    args = ["report", "--run", str(run), "--inputs", str(inputs), "--annotations", str(annotations),
            "--output-dir", str(output)]
    return args + ["--timing-run", str(timed)] if timing else args


def test_report_cli_reproduces_clustered_metrics_and_chart_data(tmp_path, archives, capsys):
    output = tmp_path / "report"
    assert main(_args(archives, output)) == 0
    assert "fictional note" not in capsys.readouterr().out
    assert all(b"fictional note" not in path.read_bytes() for path in output.iterdir())
    report = json.loads((output / "summary.json").read_bytes())
    assert report["common_valid_previews"]["excluded_prompt_ids"] == ["four"]
    assert report["common_valid_previews"]["scores"]["rules"]["residual_exposure"] == {
        "numerator": 1, "denominator": 4, "rate": 0.25,
    }
    assert report["configurations"]["laya-base"]["workflow"]["automatic_export"]["numerator"] == 3
    assert report["configurations"]["laya-base"]["unresolved_findings"] == 1
    assert report["configurations"]["qwen"]["errors"] == {"INVALID_FINDINGS": 1}
    assert report["configurations"]["qwen"]["full_split_bounds"]["residual_exposure"]["upper"]["denominator"] == 5

    pairs = _csv(output / "paired.csv")
    pair = next(row for row in pairs if (row["left"], row["right"], row["metric"]) ==
                ("laya-base", "rules", "residual_exposure"))
    assert float(pair["difference_pp"]) == 50
    assert float(pair["lower_95_pp"]) == -100
    assert float(pair["upper_95_pp"]) == 100
    assert int(pair["family_count"]) == 3
    assert int(pair["evaluable_draws"]) == 1922
    bootstrap = _csv(output / "bootstrap.csv")
    assert len(bootstrap) == 12000
    sampled = [row for row in bootstrap if (row["left"], row["right"], row["metric"]) ==
               ("laya-base", "rules", "residual_exposure")]
    assert {float(row["difference_pp"]) for row in sampled if row["difference_pp"]} == {
        -100, 20, 50, 500 / 7, 100,
    }
    assert sum(row["difference_pp"] == "" for row in sampled) == 78
    damage = next(row for row in pairs if (row["left"], row["right"], row["metric"]) ==
                  ("laya-base", "rules", "required_detail_damage"))
    assert int(damage["evaluable_draws"]) == 1388
    assert float(damage["difference_pp"]) == -100
    assert any(row["category"] == "EMAIL" and row["rate"] == "" for row in _csv(output / "metrics.csv"))
    assert len(_csv(output / "attempts.csv")) == 12
    assert len(_csv(output / "privacy-utility.csv")) == 3
    assert ET.parse(output / "privacy-utility.svg").getroot().tag == "{http://www.w3.org/2000/svg}svg"

    timing = report["timing"]["configurations"]
    assert timing["rules"]["median_ms"] == 20
    assert timing["rules"]["p95_ms"] == 29
    assert timing["rules"]["initial_load_ms"] == 7
    assert timing["laya-base"]["median_ms"] is None
    assert timing["qwen"]["timeout_attempts"] == 3
    assert timing["qwen"]["valid_timed_attempts"] == 0
    assert len(_csv(output / "timing-attempts.csv")) == 9
    assert (output / "warm-latency.svg").is_file()

    second = tmp_path / "repeat"
    assert main(_args(archives, second)) == 0
    assert {path.name: path.read_bytes() for path in output.iterdir()} == {
        path.name: path.read_bytes() for path in second.iterdir()
    }
    assert main(_args(archives, output)) == 2


def test_report_refuses_wrong_input_bytes_and_tampered_timing(tmp_path, archives, capsys):
    _, timing, inputs, _ = archives
    output = tmp_path / "report"
    before = inputs.read_bytes()
    inputs.write_bytes(before + b"\n")
    assert main(_args(archives, output)) == 2
    assert not output.exists()
    assert "input fingerprint" in capsys.readouterr().err
    inputs.write_bytes(before)

    path = timing / "manifest.json"
    changed = json.loads(path.read_bytes())
    changed["config_sha256"] = "a" * 64
    _json(path, changed)
    assert main(_args(archives, output)) == 2
    assert not output.exists()
    assert "timing archive" in capsys.readouterr().err


def test_report_allows_quality_only_and_explicitly_omits_timing(tmp_path, archives):
    output = tmp_path / "report"
    assert main(_args(archives, output, timing=False)) == 0
    report = json.loads((output / "summary.json").read_bytes())
    assert report["timing"] is None
    assert not (output / "warm-latency.svg").exists()
