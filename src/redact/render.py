"""Resolve detector spans and render automatic previews without model dependencies."""
from dataclasses import dataclass

from redact.contracts import (ContractError, DetectorConfig, Preview,
                              ValidatedDetection, validate)


@dataclass(frozen=True)
class ResolvedSpan:
    """A strict overlap component in original coordinates, retaining source IDs."""

    start: int
    end: int
    category: str
    action: str
    finding_ids: tuple[str, ...]


def resolve(text: str, validated: ValidatedDetection, *, input_revision: str,
            config: DetectorConfig) -> tuple[ResolvedSpan, ...]:
    """Resolve a COMPLETE detection; ERROR remains an explicit failure."""
    detection = _checked_detection(text, validated, input_revision=input_revision, config=config)
    if detection.status == "ERROR":
        raise ContractError("Invalid resolution status")
    return _resolve_findings(detection.findings)


def _resolve_findings(findings):
    findings = sorted(findings, key=lambda f: (f.start, f.end, f.finding_id))
    groups = []
    members = []
    end = 0
    for finding in findings:
        if members and finding.start >= end:
            groups.append(_component(members, end))
            members = []
        members.append(finding)
        end = max(end, finding.end)
    if members:
        groups.append(_component(members, end))
    return tuple(groups)


def _component(members, end):
    categories = {f.category for f in members}
    actions = {f.action for f in members}
    return ResolvedSpan(
        members[0].start, end,
        next(iter(categories)) if len(categories) == 1 else "ENTITY",
        next(iter(actions)) if len(actions) == 1 else "REVIEW",
        tuple(f.finding_id for f in members),
    )


def _checked_detection(text, validated, *, input_revision, config):
    if type(validated) is not ValidatedDetection:
        raise ContractError("Invalid validated detection")
    return validate(text, validated.detection, input_revision=input_revision,
                    config=config).detection


def preview(text: str, validated: ValidatedDetection, *, input_revision: str,
            config: DetectorConfig) -> Preview:
    """Render an automatic preview; READY is not authorization to export."""
    detection = _checked_detection(text, validated, input_revision=input_revision, config=config)
    if detection.status == "ERROR":
        return Preview(detection.config, detection.input_revision, detection.input_sha256,
                       "", frozenset(), (), "ERROR", detection.error_code)

    replacements = []
    removed = set()
    unresolved = []
    tokens = {}
    counters = {}
    for group in _resolve_findings(detection.findings):
        if group.action == "REVIEW":
            unresolved.extend(group.finding_ids)
        elif group.action == "REDACT":
            key = (group.category, text[group.start:group.end])
            if key not in tokens:
                index = counters.get(group.category, 0) + 1
                token = f"[{group.category}_{index}]"
                while token in text:
                    index += 1
                    token = f"[{group.category}_{index}]"
                counters[group.category] = index
                tokens[key] = token
            replacements.append((group.start, group.end, tokens[key]))
            removed.update(range(group.start, group.end))

    rendered_text = text
    for start, end, token in reversed(replacements):
        rendered_text = rendered_text[:start] + token + rendered_text[end:]
    return Preview(detection.config, detection.input_revision, detection.input_sha256,
                   rendered_text, frozenset(removed), tuple(unresolved),
                   "REVIEW_REQUIRED" if unresolved else "READY")
