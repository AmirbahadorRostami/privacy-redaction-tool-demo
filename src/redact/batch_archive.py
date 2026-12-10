"""Persist and verify input-only benchmark runs without joining annotations."""
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re

from .benchmark_validation import _fields, _load_json, _unique_fields, _version_one
from .contracts import (ContractError, Detection, DetectorConfig, Finding, Preview,
                        RunRecord, _finite_number, _hash, _require)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"


def _timing_key(item):
    return item["config_id"], item["prompt_id"], item.get("repetition")


def schedules(mode, config_ids, prompt_ids):
    """Yield expected configuration, prompt, repetition keys in execution order."""
    if mode == "evaluate":
        for config_id in config_ids:
            for prompt_id in prompt_ids:
                yield config_id, prompt_id, None
    else:
        for repetition in range(1, 4):
            for index, prompt_id in enumerate(prompt_ids):
                offset = (index + repetition - 1) % len(config_ids)
                for config_id in config_ids[offset:] + config_ids[:offset]:
                    yield config_id, prompt_id, repetition


def quality_payload(record, wall_ms, peak_rss_bytes):
    preview = None
    if record.preview is not None:
        preview = asdict(record.preview)
        preview["removed_positions"] = sorted(record.preview.removed_positions)
    return {
        "run_id": record.run_id, "prompt_id": record.prompt_id,
        "config_id": record.detection.config.config_id, "detection": asdict(record.detection),
        "preview": preview, "wall_ms": wall_ms, "peak_rss_bytes": peak_rss_bytes,
    }


def _quality_record(payload):
    parts = payload["detection"].copy()
    parts["config"] = DetectorConfig(**parts["config"])
    parts["findings"] = [Finding(**finding) for finding in parts["findings"]]
    detection = Detection(**parts)
    _require(payload["config_id"] == detection.config.config_id
             and payload["prompt_id"] == detection.input_revision, "archived attempt identity")
    preview = payload["preview"]
    if preview is not None:
        preview = Preview(**{**preview, "config": DetectorConfig(**preview["config"])})
    _require((preview is None) == (detection.status == "ERROR"), "archived preview status")
    return RunRecord(payload["run_id"], payload["prompt_id"], detection, preview)


class ArchiveWriter:
    def __init__(self, directory, manifest):
        self.directory = directory
        self.manifest = manifest
        self.stream = None
        self.expected = iter(schedules(manifest["mode"], manifest["detector_order"],
                                       manifest["prompt_ids"]))

    def checkpoint(self):
        temporary = self.directory / ".manifest.tmp"
        with temporary.open("wb") as stream:
            stream.write(_json(self.manifest).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.directory / "manifest.json")

    def __enter__(self):
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        self.directory.mkdir(mode=0o700)
        self.stream = (self.directory / "attempts.jsonl").open("xb")
        self.checkpoint()
        return self

    def append(self, payload):
        _require(next(self.expected, None) == _timing_key(payload), "unique scheduled attempt")
        line = _json(payload).encode("utf-8")
        self.stream.write(line)
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def __exit__(self, exc_type, exc, traceback):
        self.stream.close()
        path = self.directory / "attempts.jsonl"
        raw = path.read_bytes()
        complete_bytes = _complete_lines(raw)
        if len(raw) != len(complete_bytes):
            with path.open("r+b") as stream:
                stream.truncate(len(complete_bytes))
                os.fsync(stream.fileno())
        count = complete_bytes.count(b"\n")
        complete = exc_type is None and count == self.manifest["expected_attempts"]
        self.manifest.update(status="COMPLETE" if complete else "INCOMPLETE",
                             finished_at=datetime.now(timezone.utc).isoformat(),
                             attempt_count=count, attempts_sha256=sha256(complete_bytes).hexdigest())
        self.checkpoint()


def _complete_lines(raw):
    """A newline terminates a committed attempt in the append-only log."""
    return raw[:raw.rfind(b"\n") + 1]


def _validate_timing(payload):
    _fields(payload, ("run_id", "config_id", "prompt_id", "repetition", "wall_ms",
                      "peak_rss_bytes", "status", "error_code"), "timing attempt fields")
    status, error = payload["status"], payload["error_code"]
    _require(type(payload["repetition"]) is int
             and status in ("READY", "REVIEW_REQUIRED", "ERROR")
             and (type(error) is str and bool(error) if status == "ERROR" else error is None),
             "timing attempt status")


def _validate_hashes(hashes, field):
    _require(type(hashes) is dict, field)
    for name, digest in hashes.items():
        _require(type(name) is str and bool(name), field)
        _hash(digest, field)


def _validate_software(software):
    _fields(software, ("git_revision", "source_sha256", "lockfile_sha256"),
            "archived software fields")
    revision = software["git_revision"]
    if revision is not None:
        _require(type(revision) is str and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision)
                 is not None, "archived Git revision")
    lock = software["lockfile_sha256"]
    if lock is not None:
        _hash(lock, "archived lockfile hash")
    sources = software["source_sha256"]
    _require(bool(sources), "archived source hashes")
    _validate_hashes(sources, "archived source hashes")


def _validate_fingerprints(manifest):
    _validate_software(manifest["software"])
    _hash(manifest["inputs_sha256"], "archived input hash")
    _hash(manifest["config_sha256"], "archived run configuration hash")
    if manifest["mode"] == "timing":
        _hash(manifest["subset_sha256"], "archived timing subset hash")
    else:
        _require(manifest["subset_sha256"] is None, "quality archive timing subset")

    loaded = {row["config_id"] for row in manifest["initial_loads"] if row["error_code"] is None}
    for config_id, planned in manifest["configurations"].items():
        config = DetectorConfig(**planned["config"])
        _require(config.config_id == config_id, "archived configuration identity")
        detector = planned["detector_id"]
        _require(detector in ("rules", "laya-base", "qwen"), "archived detector identity")
        assets = planned["asset_sha256"]
        inventory = planned["asset_inventory_sha256"]
        _validate_hashes(assets, "asset hashes")
        _require(bool(assets) == (detector != "rules"), "asset hashes")
        if detector == "rules":
            _require(inventory is None, "rules asset inventory")
        elif inventory is not None or config_id in loaded:
            _hash(inventory, "asset inventory hash")


def read_archive(directory: Path):
    """Return a verified manifest and its attempt payloads, including error rows."""
    try:
        manifest = _load_json(directory / "manifest.json")
        raw = (directory / "attempts.jsonl").read_bytes()
        mode = manifest["mode"]
        status = manifest["status"]
        configs = manifest["configurations"]
        prompt_ids = manifest["prompt_ids"]
        order = manifest["detector_order"]
        _version_one(manifest)
        _require(mode in ("evaluate", "timing")
                 and status in ("RUNNING", "INCOMPLETE", "COMPLETE"), "archive manifest")
        _require(bool(prompt_ids) and len(prompt_ids) == len(set(prompt_ids))
                 and bool(order) and len(order) == len(set(order)) and configs.keys() == set(order),
                 "archive schedule")
        _validate_fingerprints(manifest)
        expected = list(schedules(mode, order, prompt_ids))
        _require(manifest["expected_attempts"] == len(expected), "archive expected count")
        if status == "RUNNING":
            raw = _complete_lines(raw)
        _require(not raw or raw.endswith(b"\n"), "complete archive line")
        payloads = [json.loads(line, object_pairs_hook=_unique_fields) for line in raw.splitlines()]
        keys = [_timing_key(payload) for payload in payloads]
        _require(keys == expected[:len(keys)], "archive attempts or order")
        if status != "RUNNING":
            _require(manifest["attempts_sha256"] == sha256(raw).hexdigest()
                     and manifest["attempt_count"] == len(keys), "archive fingerprint or count")
        if status == "COMPLETE":
            _require(len(keys) == len(expected), "archive completeness")
        for payload in payloads:
            _require(payload["run_id"] == manifest["run_id"], "archived run identity")
            wall_ms = payload["wall_ms"]
            memory = payload["peak_rss_bytes"]
            _require(wall_ms is None or (_finite_number(wall_ms) and wall_ms >= 0), "attempt wall time")
            _require(memory is None or (type(memory) is int and memory >= 0), "attempt peak memory")
            if mode == "timing":
                _validate_timing(payload)
            else:
                record = _quality_record(payload)
                planned = configs[payload["config_id"]]
                _require(asdict(record.detection.config) == planned["config"]
                         and record.detection.detector_id == planned["detector_id"],
                         "archived detector configuration")
        return manifest, payloads
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RecursionError) as error:
        if isinstance(error, ContractError):
            raise
        raise ContractError("Invalid run archive") from None


def load_quality_records(directory: Path):
    """Return the complete round-tripped RunRecords consumed by A13 scoring."""
    manifest, payloads = read_archive(directory)
    _require(manifest["mode"] == "evaluate" and manifest["status"] == "COMPLETE",
             "complete quality archive")
    return manifest, [_quality_record(payload) for payload in payloads]


def archive_summary(directory):
    manifest, payloads = read_archive(directory)
    statuses = Counter()
    errors = Counter()
    for row in payloads:
        if manifest["mode"] == "evaluate":
            status = row["preview"]["status"] if row["preview"] is not None else "ERROR"
            error = row["detection"]["error_code"]
        else:
            status, error = row["status"], row["error_code"]
        statuses[status] += 1
        if error is not None:
            errors[error] += 1
    return {
        "run_id": manifest["run_id"],
        "mode": manifest["mode"],
        "status": "COMPLETE" if manifest["status"] == "COMPLETE" else "INCOMPLETE",
        "attempt_count": len(payloads), "expected_attempts": manifest["expected_attempts"],
        "statuses": dict(statuses), "errors": dict(errors),
    }
