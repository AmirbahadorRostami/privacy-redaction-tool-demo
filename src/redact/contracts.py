"""Shared immutable records using original Python Unicode coordinates."""
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import math
import re

CATEGORIES = ("PERSON", "EMAIL", "PHONE", "HOME_ADDRESS", "DOB")
ACTIONS = ("REDACT", "KEEP", "REVIEW")


class ContractError(ValueError):
    """Sanitized failure: messages contain field names, never source content."""


def _require(condition, field):
    if not condition:
        raise ContractError(f"Invalid {field}")


def _label(value, field):
    _require(type(value) is str and bool(value.strip()), field)


def _hash(value, field):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None, field)


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _utf8(value, field):
    _require(type(value) is str, field)
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError:
        raise ContractError(f"Invalid {field} encoding") from None


def _identity(record):
    _require(type(record.config) is DetectorConfig, "config")
    _label(record.input_revision, "input_revision")
    _hash(record.input_sha256, "input_sha256")


def _current(text, record, input_revision, config):
    _require(type(text) is str, "text")
    _label(input_revision, "input_revision")
    _require(type(config) is DetectorConfig, "config")
    _require(record.input_revision == input_revision, "stale input revision")
    _require(record.config == config, "stale configuration")
    _require(record.input_sha256 == sha256(_utf8(text, "text")).hexdigest(), "stale source")


def _error_status(record):
    if record.status == "ERROR":
        _require(type(record.error_code) is str and re.fullmatch(r"[A-Z][A-Z0-9_]*", record.error_code) is not None, "error_code")
    else:
        _require(record.error_code is None, "error_code")


@dataclass(frozen=True)
class DetectorConfig:
    config_id: str
    revision: str
    policy_id: str
    policy_revision: str


    def __post_init__(self):
        for name in ("config_id", "revision", "policy_id"):
            _label(getattr(self, name), name)
        _hash(self.policy_revision, "policy_revision")


@dataclass(frozen=True)
class Finding:
    finding_id: str
    start: int
    end: int
    category: str
    action: str
    origin: str
    score: float | None = None


    def __post_init__(self):
        _label(self.finding_id, "finding_id")
        _label(self.origin, "origin")
        _require(type(self.start) is int and type(self.end) is int and 0 <= self.start < self.end, "span")
        _require(type(self.category) is str and self.category in CATEGORIES, "category")
        _require(type(self.action) is str and self.action in ACTIONS, "action")
        if self.score is not None:
            _require(_finite_number(self.score) and 0 <= self.score <= 1, "score")


@dataclass(frozen=True)
class Detection:
    detector_id: str
    config: DetectorConfig
    input_revision: str
    input_sha256: str
    status: str
    findings: tuple[Finding, ...] = ()
    error_code: str | None = None
    timing_ms: float | None = None


    def __post_init__(self):
        _label(self.detector_id, "detector_id")
        _identity(self)
        _require(type(self.status) is str and self.status in ("COMPLETE", "ERROR"), "status")
        _require(type(self.findings) in (tuple, list), "findings")
        object.__setattr__(self, "findings", tuple(self.findings))
        _require(all(type(f) is Finding for f in self.findings), "findings")
        _require(len({f.finding_id for f in self.findings}) == len(self.findings), "duplicate finding IDs")
        _error_status(self)
        _require(self.status != "ERROR" or not self.findings, "error findings")
        if self.timing_ms is not None:
            _require(_finite_number(self.timing_ms) and self.timing_ms >= 0, "timing_ms")


@dataclass(frozen=True)
class ValidatedDetection:
    detection: Detection


def validate(text, detection, *, input_revision, config):
    _require(type(detection) is Detection, "detection")
    _current(text, detection, input_revision, config)
    _require(all(f.end <= len(text) for f in detection.findings), "span bounds")
    return ValidatedDetection(detection)


@dataclass(frozen=True)
class Preview:
    config: DetectorConfig
    input_revision: str
    input_sha256: str
    rendered_text: str
    removed_positions: frozenset[int]
    unresolved_ids: tuple[str, ...]
    status: str
    error_code: str | None = None


    def __post_init__(self):
        _identity(self)
        _require(type(self.rendered_text) is str, "rendered_text")
        _require(type(self.status) is str and self.status in ("READY", "REVIEW_REQUIRED", "ERROR"), "status")
        _require(type(self.removed_positions) in (set, frozenset, tuple, list), "removed_positions")
        _require(all(type(p) is int and p >= 0 for p in self.removed_positions), "removed_positions")
        object.__setattr__(self, "removed_positions", frozenset(self.removed_positions))
        _require(type(self.unresolved_ids) in (tuple, list), "unresolved_ids")
        object.__setattr__(self, "unresolved_ids", tuple(self.unresolved_ids))
        for value in self.unresolved_ids:
            _label(value, "unresolved_id")
        _require(len(set(self.unresolved_ids)) == len(self.unresolved_ids), "duplicate unresolved IDs")
        _error_status(self)
        _require((self.status == "REVIEW_REQUIRED") == bool(self.unresolved_ids), "review status")
        if self.status == "ERROR":
            _require(not self.rendered_text and not self.removed_positions, "error preview")


def validate_preview(text, preview, *, input_revision, config):
    _require(type(preview) is Preview, "preview")
    _current(text, preview, input_revision, config)
    _require(all(p < len(text) for p in preview.removed_positions), "removed_positions bounds")
    return preview


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    config: DetectorConfig
    code_revision: str
    dataset_revision: str
    started_at: str
    status: str
    asset_hashes: tuple[tuple[str, str], ...] = ()


    def __post_init__(self):
        for name in ("run_id", "code_revision", "dataset_revision"):
            _label(getattr(self, name), name)
        _require(type(self.config) is DetectorConfig, "config")
        _require(type(self.status) is str and self.status in ("RUNNING", "COMPLETE", "INCOMPLETE"), "run status")
        _require(type(self.started_at) is str, "started_at")
        try:
            stamp = datetime.fromisoformat(self.started_at)
        except ValueError:
            raise ContractError("Invalid started_at") from None
        _require(stamp.tzinfo is not None and stamp.utcoffset() is not None, "started_at timezone")
        _require(type(self.asset_hashes) in (tuple, list), "asset_hashes")
        entries = []
        for entry in self.asset_hashes:
            _require(type(entry) in (tuple, list) and len(entry) == 2, "asset_hashes")
            name, digest = entry
            _label(name, "asset_id")
            _hash(digest, "asset hash")
            entries.append((name, digest))
        _require(len({name for name, _ in entries}) == len(entries), "duplicate assets")
        object.__setattr__(self, "asset_hashes", tuple(entries))


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    prompt_id: str
    detection: Detection
    preview: Preview | None = None


    def __post_init__(self):
        _label(self.run_id, "run_id")
        _label(self.prompt_id, "prompt_id")
        _require(type(self.detection) is Detection, "detection")
        if self.preview is not None:
            _require(type(self.preview) is Preview, "preview")
            for name in ("config", "input_revision", "input_sha256"):
                _require(getattr(self.detection, name) == getattr(self.preview, name), "preview identity")
            _require((self.detection.status == "ERROR") == (self.preview.status == "ERROR"), "preview error status")
