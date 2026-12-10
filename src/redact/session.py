"""In-memory review actions and export authorization for a single UI session."""
from dataclasses import dataclass, replace
from threading import RLock
from uuid import uuid4

from .contracts import (Detection, DetectorConfig, Finding, Preview, _require, _utf8,
                        validate, validate_preview)
from .render import ResolvedSpan, preview, resolve


@dataclass(frozen=True, repr=False)
class AnalysisRequest:
    text: str
    detector_id: str
    config: DetectorConfig
    revision: str


@dataclass(frozen=True, repr=False)
class ReviewResult:
    request: AnalysisRequest
    automatic: Detection
    corrected: Detection
    preview: Preview
    groups: tuple[ResolvedSpan, ...]
    view_id: str


class ReviewSession:
    def __init__(self):
        self._lock = RLock()
        self.request: AnalysisRequest | None = None
        self.result: ReviewResult | None = None

    def begin(self, text: str, detector_id: str, config: DetectorConfig) -> AnalysisRequest:
        with self._lock:
            self.reset()
            self.request = AnalysisRequest(text, detector_id, config, uuid4().hex)
            return self.request

    def reset(self):
        with self._lock:
            self.result = None
            self.request = None

    def accept(self, request: AnalysisRequest, detection: Detection, proposed: Preview) -> bool:
        """Accept one validated response for the exact active request."""
        with self._lock:
            if (request is not self.request or self.result is not None
                    or detection.input_revision != request.revision
                    or proposed.input_revision != request.revision):
                return False
            _require(detection.detector_id == request.detector_id, "detector identity")
            _require((detection.status == "ERROR") == (proposed.status == "ERROR"),
                     "preview error status")
            self._set_result(request, detection, detection, proposed)
            return True

    def set_action(self, view_id: str, finding_ids: tuple[str, ...], action: str):
        """Resolve every finding in one current overlap component."""
        with self._lock:
            request, result = self._editable(view_id)
            _require(action in ("KEEP", "REDACT"), "review action")
            _require(any(group.finding_ids == finding_ids for group in result.groups),
                     "review group")
            findings = tuple(
                replace(finding, action=action) if finding.finding_id in finding_ids else finding
                for finding in result.corrected.findings
            )
            self._update(request, result, findings)

    def add_redaction(self, view_id: str, quote: str, occurrence: int, category: str):
        with self._lock:
            request, result = self._editable(view_id)
            _require(bool(_utf8(quote, "quotation")), "nonempty quotation")
            matches = [start for start in range(len(request.text))
                       if request.text.startswith(quote, start)]
            _require(type(occurrence) is int and 1 <= occurrence <= len(matches),
                     "quotation occurrence")
            start = matches[occurrence - 1]
            finding = Finding(f"manual-{uuid4().hex}", start, start + len(quote),
                              category, "REDACT", "manual")
            self._update(request, result, (*result.corrected.findings, finding))

    def renew_view(self, view_id: str) -> bool:
        """Publish the current preview again after a rejected manual submission."""
        with self._lock:
            result = self.result
            if result is None or result.view_id != view_id:
                return False
            self.result = replace(result, view_id=uuid4().hex)
            return True

    def export(self, view_id: str) -> str:
        """Return text only for the current, fully resolved view."""
        with self._lock:
            request, result = self._editable(view_id)
            _require(result.preview.status == "READY", "export status")
            return validate_preview(request.text, result.preview,
                                    input_revision=request.revision,
                                    config=request.config).rendered_text

    def _editable(self, view_id):
        request, result = self.request, self.result
        _require(request is not None and result is not None and result.view_id == view_id
                 and result.preview.status != "ERROR", "current review")
        return request, result

    def _update(self, request, result, findings):
        corrected = replace(result.corrected, findings=findings)
        identity = {"input_revision": request.revision, "config": request.config}
        validated = validate(request.text, corrected, **identity)
        proposed = preview(request.text, validated, **identity)
        self._set_result(request, result.automatic, corrected, proposed)

    def _set_result(self, request, automatic, corrected, proposed):
        identity = {"input_revision": request.revision, "config": request.config}
        validated = validate(request.text, corrected, **identity)
        validate_preview(request.text, proposed, **identity)
        groups = () if corrected.status == "ERROR" else resolve(request.text, validated, **identity)
        unresolved = tuple(finding_id for group in groups if group.action == "REVIEW"
                           for finding_id in group.finding_ids)
        _require(unresolved == proposed.unresolved_ids, "unresolved findings")
        self.result = ReviewResult(request, automatic, corrected, proposed, groups, uuid4().hex)
