"""Dispatch detector attempts through shared validation and automatic rendering."""
from hashlib import sha256

from .contracts import (ContractError, Detection, DetectorConfig, Preview, _label,
                        _require, _utf8, validate)
from .policy import Policy
from .render import preview
from .scanner import MAX_INPUT_CHARS

DETECTOR_IDS = ("rules", "laya-base", "qwen")


def _adapter(detector_id):
    if detector_id == "rules":
        from .detectors import rules

        return rules.detect, rules.RULES_REVISION
    if detector_id == "laya-base":
        from .detectors import laya

        return laya.detect, laya.LAYA_REVISION
    if detector_id == "qwen":
        from .detectors import qwen

        return qwen.detect, qwen.QWEN_REVISION
    raise ContractError("Invalid detector ID")


def make_config(detector_id: str, policy: Policy) -> DetectorConfig:
    """Bind a default detector configuration to the selected local policy."""
    _, revision = _adapter(detector_id)
    return DetectorConfig(detector_id, revision, policy.policy_id, policy.revision)


def analyze(text: str, policy: Policy, config: DetectorConfig, *, detector_id: str,
            input_revision: str, runtime=None) -> tuple[Detection, Preview]:
    """Run one automatic attempt with the selected adapter and caller-owned runtime."""
    source = _utf8(text, "text")
    _label(input_revision, "input_revision")
    _require(type(config) is DetectorConfig, "config")
    _require(type(policy) is Policy, "policy")
    detect, _ = _adapter(detector_id)

    def error(code):
        return Detection(detector_id, config, input_revision, sha256(source).hexdigest(),
                         "ERROR", error_code=code)

    try:
        if len(text) > MAX_INPUT_CHARS:
            detection = error("INPUT_TOO_LONG")
        elif detector_id == "rules":
            detection = detect(text, policy, config, input_revision=input_revision)
        elif runtime is None:
            detection = error("RUNTIME_UNAVAILABLE")
        else:
            detection = detect(text, policy, config, input_revision=input_revision,
                               runtime=runtime)
        validated = validate(text, detection, input_revision=input_revision, config=config)
        _require(detection.detector_id == detector_id, "detector identity")
    except ContractError:
        detection = error("INVALID_FINDINGS")
        validated = validate(text, detection, input_revision=input_revision, config=config)

    return detection, preview(text, validated, input_revision=input_revision, config=config)
