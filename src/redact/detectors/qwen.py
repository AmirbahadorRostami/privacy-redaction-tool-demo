"""Full-prompt Qwen discovery with strict evidence grounding."""
from hashlib import sha256
import re
from time import perf_counter

from ..context import sentence_context
from ..contracts import (ACTIONS, CATEGORIES, ContractError, Detection, DetectorConfig,
                         Finding, _label, _require, _utf8, validate)
from ..laya_runtime import RuntimeFailure, TokenOverflow, quiet_runtime
from ..policy import Policy
from ..smoke import qwen_messages
from ..smoke_probe import QwenOutputLimit, ground_qwen_response

QWEN_REVISION = "qwen-v1"
_PROTOCOL_MARKER_START = re.compile(r"<(?=\||/?(?:tool_call|tool_response|think)>)")


def detect(text, policy, config, *, input_revision, runtime):
    """Return a shared detection using the supplied local inference boundary."""
    started = perf_counter()
    source_hash = sha256(_utf8(text, "text")).hexdigest()
    _require(type(config) is DetectorConfig, "config")
    _require(type(policy) is Policy, "policy")
    _label(input_revision, "input_revision")

    def error(code):
        return Detection("qwen", config, input_revision, source_hash, "ERROR",
                         error_code=code, timing_ms=(perf_counter() - started) * 1000)

    try:
        policy.validate_config(config)
    except ContractError:
        return error("CONFIGURATION_MISMATCH")
    if config.revision != QWEN_REVISION:
        return error("UNSUPPORTED_CONFIGURATION")
    try:
        _require(policy.categories == CATEGORIES and policy.actions == ACTIONS
                 and bool(_utf8(policy.instruction_text, "policy instructions").strip()),
                 "policy")
    except ContractError:
        return error("UNSUPPORTED_POLICY")

    messages = qwen_messages({"text": text}, policy)
    # Keep pinned protocol marker spellings out of the user channel's token stream.
    user = messages[1]
    user["content"] = _PROTOCOL_MARKER_START.sub(r"\\u003c", user["content"])
    try:
        with quiet_runtime():
            raw = runtime.predict(messages)
    except TokenOverflow:
        return error("TOKEN_LIMIT")
    except RuntimeFailure:
        return error("RUNTIME_UNAVAILABLE")
    except Exception:
        return error("INFERENCE_ERROR")

    try:
        grounded = ground_qwen_response(raw, text)
    except QwenOutputLimit:
        return error("OUTPUT_LIMIT")
    except ContractError:
        return error("INVALID_RESPONSE")

    findings = tuple(
        Finding(f"qwen-{index}", start, end, finding["category"],
                finding["action"], QWEN_REVISION)
        for index, (finding, start, end) in enumerate(grounded, start=1)
    )
    detection = Detection("qwen", config, input_revision, source_hash, "COMPLETE",
                          findings, timing_ms=(perf_counter() - started) * 1000)
    validate(text, detection, input_revision=input_revision, config=config)
    return detection


def review_context(text, detection, *, input_revision, config):
    """Derive preview-only display sentences for a current Qwen detection."""
    validate(text, detection, input_revision=input_revision, config=config)
    _require(detection.detector_id == "qwen", "Qwen detection")
    if detection.status == "ERROR":
        return None
    return {finding.finding_id: tuple(sentence_context(text, finding.start, finding.end))
            for finding in detection.findings}
