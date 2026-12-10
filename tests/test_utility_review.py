"""Exercise blinded review commands on complete, fictional A14 archives."""
import json
import random
import re

import pytest

from redact.batch_archive import load_quality_records
from redact.cli import main
from test_report import archives


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, document):
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _packets_args(archives, subset, output):
    quality, _, inputs, _ = archives
    return ["utility-packets", "--run", str(quality), "--inputs", str(inputs),
            "--subset", str(subset), "--output-dir", str(output)]


def _ratings_args(packets, first, second, output):
    return ["utility-ratings", "--index", str(packets / "coordinator" / "rating-index.json"),
            "--ratings", str(first), str(second), "--output-dir", str(output)]


def test_packets_blind_each_reviewer_and_preserve_missing_outputs(tmp_path, archives, monkeypatch, capsys):
    quality, _, inputs, _ = archives
    subset = _write(tmp_path / "subset.json", {"schema_version": 1, "prompt_ids": ["three", "four"]})
    output = tmp_path / "packets"
    shuffled = []

    def alternate_order(self, items):
        shuffled.append(len(items))
        if len(shuffled) % 2:
            items.reverse()

    monkeypatch.setattr(random.SystemRandom, "shuffle", alternate_order)
    assert main(_packets_args(archives, subset, output)) == 0
    assert shuffled == [3, 3, 3, 3]

    private = output / "coordinator"
    key = _read(private / "decode-key.json")
    index = _read(private / "rating-index.json")
    assert key["run_id"] == quality.name
    assert key["packet_id"] == index["packet_id"]
    assert len(key["items"]) == 6 and all(re.fullmatch("[0-9a-f]{32}", ID) for ID in key["items"])
    assert list(index["items"].values()).count(False) == 1
    assert set(index["items"]) == set(key["items"])
    assert "INVALID_FINDINGS" not in capsys.readouterr().out

    manifest, records = load_quality_records(quality)
    expected_output = {(record.prompt_id, record.detection.config.config_id):
                       record.preview.rendered_text if record.preview is not None else None
                       for record in records}
    instructions = {row["prompt_id"]: row["task_instruction"]
                    for row in map(json.loads, inputs.read_bytes().splitlines())}
    orders = {}
    for reviewer in ("reviewer-1", "reviewer-2"):
        folder = output / reviewer
        assert {path.name for path in folder.iterdir()} == {"packet.json", "ratings.json"}
        packet = _read(folder / "packet.json")
        template = _read(folder / "ratings.json")
        assert set(packet) == {"schema_version", "packet_id", "reviewer_id", "rubric", "cases"}
        assert set(packet["rubric"]) == {"retained", "partly_retained", "lost"}
        assert packet["packet_id"] == template["packet_id"] == key["packet_id"]
        assert packet["reviewer_id"] == template["reviewer_id"] == reviewer
        assert len(packet["cases"]) == 2
        available = []
        for case in packet["cases"]:
            assert set(case) == {"case_id", "task_instruction", "outputs"}
            assert re.fullmatch("[0-9a-f]{32}", case["case_id"])
            assert len(case["outputs"]) == 3
            ordered_config_ids = []
            for item in case["outputs"]:
                assert set(item) == {"item_id", "output"}
                mapping = key["items"][item["item_id"]]
                identity = (mapping["prompt_id"], mapping["config_id"])
                assert mapping["detector_id"] == identity[1]
                assert case["task_instruction"] == instructions[identity[0]]
                assert item["output"] == expected_output[identity]
                assert index["items"][item["item_id"]] == (item["output"] is not None)
                if item["output"] is not None:
                    available.append({"item_id": item["item_id"], "rating": None})
                ordered_config_ids.append(identity[1])
            orders[reviewer, identity[0]] = ordered_config_ids
        assert template["ratings"] == available
    assert orders["reviewer-1", "three"] == manifest["detector_order"][::-1]
    assert orders["reviewer-2", "three"] == manifest["detector_order"]

    before = (private / "decode-key.json").read_bytes()
    assert main(_packets_args(archives, subset, output)) == 2
    assert (private / "decode-key.json").read_bytes() == before


@pytest.mark.parametrize("problem", ["duplicate", "unknown", "fingerprint", "modified-preview", "timing",
                                    "test-quota"])
def test_packets_reject_invalid_inputs_without_publishing(tmp_path, archives, problem, capsys):
    quality, timing, inputs, labels = archives
    prompt_ids = ["four"]
    if problem in ("duplicate", "unknown"):
        prompt_ids.append("four" if problem == "duplicate" else "unknown")
    if problem == "fingerprint":
        inputs.write_bytes(inputs.read_bytes() + b"\n")
    if problem == "timing":
        archives = (timing, timing, inputs, labels)
    if problem == "modified-preview":
        from hashlib import sha256

        path = quality / "attempts.jsonl"
        attempts = list(map(json.loads, path.read_bytes().splitlines()))
        row = next(row for row in attempts if row["prompt_id"] == "four" and row["preview"])
        row["preview"]["rendered_text"] = "fictional substitute"
        raw = "".join(json.dumps(row) + "\n" for row in attempts).encode()
        path.write_bytes(raw)
        manifest = quality / "manifest.json"
        _write(manifest, {**_read(manifest), "attempts_sha256": sha256(raw).hexdigest()})
    if problem in ("test-quota", "test-configurations"):
        from hashlib import sha256

        rows = [{**row, "split": "test"} for row in map(json.loads, inputs.read_bytes().splitlines())]
        raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
        inputs.write_bytes(raw)
        manifest = quality / "manifest.json"
        _write(manifest, {**_read(manifest), "split": "test", "inputs_sha256": sha256(raw).hexdigest()})
    subset = _write(tmp_path / "subset.json", {"schema_version": 1, "prompt_ids": prompt_ids})
    output = tmp_path / "refused"
    assert main(_packets_args(archives, subset, output)) == 2
    assert not output.exists()
    diagnostic = capsys.readouterr().err
    assert diagnostic and "fictional substitute" not in diagnostic


def test_ratings_capture_preserves_both_submissions_and_blind_agreement(tmp_path, archives):
    subset = _write(tmp_path / "subset.json", {"schema_version": 1, "prompt_ids": ["four"]})
    packets = tmp_path / "packets"
    assert main(_packets_args(archives, subset, packets)) == 0
    submissions = [packets / reviewer / "ratings.json" for reviewer in ("reviewer-1", "reviewer-2")]
    first, second = map(_read, submissions)
    ratings = {row["item_id"]: rating for row, rating in zip(first["ratings"], ["retained", "lost"])}
    disagreement = first["ratings"][1]["item_id"]
    for row in first["ratings"]:
        row["rating"] = ratings[row["item_id"]]
    for row in second["ratings"]:
        row["rating"] = "partly_retained" if row["item_id"] == disagreement else ratings[row["item_id"]]
    for path, document in zip(submissions, (first, second)):
        _write(path, document)
    output = tmp_path / "ratings"
    assert main(_ratings_args(packets, *reversed(submissions), output)) == 0

    for path, reviewer in zip(submissions, ("reviewer-1", "reviewer-2")):
        assert (output / f"{reviewer}.json").read_bytes() == path.read_bytes()
    report = _read(output / "agreement.json")
    assert report["packet_id"] == first["packet_id"]
    assert report["agreement"] == {"agreed": 1, "paired": 2, "rate": 0.5}
    assert report["disagreements"] == [{"item_id": disagreement, "reviewer-1": "lost",
                                       "reviewer-2": "partly_retained"}]
    assert len(report["missing_item_ids"]) == 1
    assert "config_id" not in json.dumps(report) and "prompt_id" not in json.dumps(report)


@pytest.mark.parametrize("problem", ["same-reviewer", "wrong-release", "duplicate", "missing-output",
                                    "unrated", "unknown-rating", "omitted"])
def test_ratings_reject_invalid_submissions_without_publishing(tmp_path, archives, problem, capsys):
    subset = _write(tmp_path / "subset.json", {"schema_version": 1, "prompt_ids": ["four"]})
    packets = tmp_path / "packets"
    assert main(_packets_args(archives, subset, packets)) == 0
    first, second = [_read(packets / reviewer / "ratings.json")
                     for reviewer in ("reviewer-1", "reviewer-2")]
    for submission in (first, second):
        for row in submission["ratings"]:
            row["rating"] = "retained"
    if problem == "same-reviewer":
        second["reviewer_id"] = first["reviewer_id"]
    elif problem == "wrong-release":
        second["packet_id"] = "f" * 32
    elif problem == "duplicate":
        second["ratings"].append(second["ratings"][0])
    elif problem == "missing-output":
        index = _read(packets / "coordinator" / "rating-index.json")
        missing = next(item_id for item_id, available in index["items"].items() if not available)
        second["ratings"].append({"item_id": missing, "rating": "lost"})
    elif problem == "omitted":
        second["ratings"].pop()
    else:
        second["ratings"][0]["rating"] = None if problem == "unrated" else "fictional private comment"
    first_path = _write(tmp_path / "first.json", first)
    second_path = _write(tmp_path / "second.json", second)
    output = tmp_path / "refused"
    assert main(_ratings_args(packets, first_path, second_path, output)) == 2
    assert not output.exists()
    assert "fictional private comment" not in capsys.readouterr().err


def test_ratings_accepts_two_empty_submissions_when_every_output_is_missing(tmp_path):
    packet_id = "a" * 32
    item_id = "b" * 32
    packets = tmp_path / "packets"
    (packets / "coordinator").mkdir(parents=True)
    _write(packets / "coordinator" / "rating-index.json",
           {"schema_version": 1, "packet_id": packet_id, "items": {item_id: False}})
    submissions = [_write(tmp_path / f"{reviewer}.json", {
        "schema_version": 1, "packet_id": packet_id, "reviewer_id": reviewer, "ratings": [],
    }) for reviewer in ("reviewer-1", "reviewer-2")]
    output = tmp_path / "ratings"
    assert main(_ratings_args(packets, *submissions, output)) == 0
    result = _read(output / "agreement.json")
    assert result["agreement"] == {"agreed": 0, "paired": 0, "rate": None}
    assert result["missing_item_ids"] == [item_id]
