"""Score archived automatic previews against separate adjudicated annotations."""

from collections.abc import Mapping

from .benchmark_validation import SPLITS, _annotation_report, _validated_splits
from .contracts import CATEGORIES, DetectorConfig, RunRecord, _label, _require, validate
from .render import preview


def score_previews(prompts, annotations, records, *,
                   configurations: Mapping[DetectorConfig, str], split):
    """Return JSON-ready prompt counts and summaries for one benchmark split.

    Use a benchmark manifest, an adjudicated annotation bundle, one RunRecord
    for every selected prompt and configuration. Pass frozen DetectorConfigs
    mapped to their expected detector IDs from the run plan.
    Archived failures are explicit ERROR attempts. An incomplete or inconsistent
    archive raises ContractError. This function consumes artifacts already
    loaded by the caller and does not invoke detectors or read label files.
    """
    _require(split in SPLITS, "scoring split")
    by_id, _ = _validated_splits(prompts)
    selected = {key: row for key, row in by_id.items() if row["split"] == split}
    _require(bool(selected), "prompts for scoring split")

    _require(type(annotations) is dict and annotations.get("kind") == "adjudicated",
             "adjudicated annotations")
    _annotation_report(by_id, annotations)
    labels = {item["prompt_id"]: item for item in annotations["examples"]}
    _require(selected.keys() <= labels.keys(), "annotation coverage")

    _require(isinstance(configurations, Mapping) and bool(configurations), "configurations")
    configs = {}
    policy = (annotations["policy_id"], annotations["policy_revision"])
    for config, detector_id in configurations.items():
        _require(type(config) is DetectorConfig, "configuration")
        _label(detector_id, "expected detector ID")
        _require(config.config_id not in configs, "duplicate configuration ID")
        _require((config.policy_id, config.policy_revision) == policy,
                 "configuration policy mismatch")
        configs[config.config_id] = (config, detector_id)

    by_config = {config_id: {} for config_id in sorted(configs)}
    for record in records:
        _require(type(record) is RunRecord, "run record")
        prompt_id = record.prompt_id
        _require(prompt_id in selected, "attempt outside scoring split")
        config = record.detection.config
        config_id = config.config_id
        expected_config, expected_detector = configs.get(config_id, (None, None))
        _require(config == expected_config, "attempt configuration")
        _require(record.detection.detector_id == expected_detector, "attempt detector identity")
        _require(prompt_id not in by_config[config_id], "duplicate attempt")
        by_config[config_id][prompt_id] = _score_attempt(selected[prompt_id], labels[prompt_id],
                                                         record, config)

    _require(all(rows.keys() == selected.keys() for rows in by_config.values()),
             "attempt coverage")
    prompt_ids = sorted(selected)
    common_ids = [key for key in prompt_ids
                  if all(rows[key]["status"] != "ERROR" for rows in by_config.values())]
    excluded_ids = sorted(selected.keys() - set(common_ids))
    return {
        "split": split,
        "attempts": [rows[key] for rows in by_config.values() for key in prompt_ids],
        "configurations": {name: _summarize(rows.values()) for name, rows in by_config.items()},
        "common_valid_previews": {
            "prompt_count": len(common_ids),
            "excluded_count": len(excluded_ids),
            "prompt_ids": common_ids,
            "excluded_prompt_ids": excluded_ids,
            "scores": {name: _preview_scores([rows[key] for key in common_ids])
                       for name, rows in by_config.items()},
        },
    }


def _score_attempt(row, label, record, config):
    detection = record.detection
    revision = detection.input_revision
    text = row["text"]
    validated = validate(text, detection, input_revision=revision, config=config)
    automatic = preview(text, validated, input_revision=revision, config=config)
    valid = automatic.status != "ERROR"
    _require(record.preview == automatic or (not valid and record.preview is None),
             "archived automatic preview")
    removed = automatic.removed_positions
    protected = [span for span in label["spans"] if span["action"] != "KEEP"]
    sensitive = [span for span in protected if span["action"] == "REDACT"]
    safe_details = label["safe_details"]

    sensitive_by_category = dict.fromkeys(CATEGORIES, 0)
    exposed_by_category = dict.fromkeys(CATEGORIES, 0)
    for span in sensitive:
        category = span["category"]
        sensitive_by_category[category] += 1
        if valid and not removed.issuperset(range(span["start"], span["end"])):
            exposed_by_category[category] += 1

    return {
        "prompt_id": row["prompt_id"],
        "split": row["split"],
        "stratum": row["stratum"],
        "family_id": row["family_id"],
        "run_id": record.run_id,
        "config_id": config.config_id,
        "detector_id": detection.detector_id,
        "status": automatic.status,
        "error_code": automatic.error_code,
        "unresolved_findings": len(automatic.unresolved_ids),
        "safe_only": not protected,
        "sensitive_spans": len(sensitive),
        "safe_details": len(safe_details),
        "exposed_spans": sum(exposed_by_category.values()) if valid else None,
        "damaged_safe_details": sum(not removed.isdisjoint(range(span["start"], span["end"]))
                                    for span in safe_details) if valid else None,
        "removed_codepoints": len(removed) if valid else None,
        "exposure_by_category": {
            category: _rate(exposed_by_category[category] if valid else None, count)
            for category, count in sensitive_by_category.items()
        },
    }


def _rate(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "rate": numerator / denominator if numerator is not None and denominator else None}


def _preview_scores(rows):
    sensitive = [row for row in rows if row["sensitive_spans"]]
    exportable_sensitive = [row for row in sensitive if row["status"] == "READY"]
    safe_only = [row for row in rows if row["safe_only"]]
    return {
        "residual_exposure": _span_rate(rows, "exposed_spans", "sensitive_spans"),
        "required_detail_damage": _span_rate(rows, "damaged_safe_details", "safe_details"),
        "prompt_leakage": _rate(sum(row["exposed_spans"] > 0 for row in sensitive), len(sensitive)),
        "automatic_export_leakage": _rate(sum(row["exposed_spans"] > 0 for row in exportable_sensitive),
                                          len(exportable_sensitive)),
        "safe_only_false_positives": _rate(sum(row["removed_codepoints"] > 0 for row in safe_only),
                                           len(safe_only)),
        "exposure_by_category": {
            category: _span_rate([row["exposure_by_category"][category] for row in rows],
                                 "numerator", "denominator")
            for category in CATEGORIES
        },
    }


def _span_rate(rows, numerator, denominator):
    return _rate(sum(row[numerator] for row in rows), sum(row[denominator] for row in rows))


def _failure_bounds(valid, failed, numerator, denominator):
    observed = sum(row[numerator] for row in valid)
    unknown = sum(row[denominator] for row in failed)
    total = sum(row[denominator] for row in valid) + unknown
    return {"lower": _rate(observed, total), "upper": _rate(observed + unknown, total)}


def _summarize(rows):
    valid = [row for row in rows if row["status"] != "ERROR"]
    failed = [row for row in rows if row["status"] == "ERROR"]
    attempts = len(rows)
    ready = sum(row["status"] == "READY" for row in valid)
    return {
        "valid_preview_scores": _preview_scores(valid),
        "full_split_bounds": {
            "residual_exposure": _failure_bounds(valid, failed, "exposed_spans", "sensitive_spans"),
            "required_detail_damage": _failure_bounds(valid, failed, "damaged_safe_details", "safe_details"),
        },
        "workflow": {
            "valid_preview": _rate(len(valid), attempts),
            "ready": _rate(ready, attempts),
            "review_required": _rate(len(valid) - ready, attempts),
            "error": _rate(len(failed), attempts),
            "automatic_export": _rate(ready, attempts),
            "blocked": _rate(attempts - ready, attempts),
        },
    }
