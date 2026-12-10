"""Create reproducible local tables and plots from complete benchmark archives."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .batch import _read_input_rows
from .batch_archive import load_quality_records, read_archive
from .benchmark_validation import _unique_fields
from .contracts import CATEGORIES, ContractError, DetectorConfig, _require
from .evaluate import score_previews
from .report_charts import latency_chart, privacy_utility_chart
from .report_statistics import DRAWS, PRIMARY, paired_comparisons, percentile

_PAIR_FIELDS = ("left", "right", "metric", "left_numerator", "left_denominator",
                "right_numerator", "right_denominator", "difference_pp")
_TIMING_FIELDS = ("run_id", "config_id", "prompt_id", "repetition", "status", "error_code",
                  "wall_ms", "peak_rss_bytes")
_LATENCY_FIELDS = ("config_id", "attempts", "valid_previews", "valid_timed_attempts",
                   "error_attempts", "timeout_attempts", "median_ms", "p95_ms",
                   "initial_load_ms", "peak_observed_rss_bytes")


def add_command(commands):
    parser = commands.add_parser("report", help="Report on a verified quality archive.")
    parser.add_argument("--run", "--run-dir", type=Path, required=True, help="Complete quality archive.")
    parser.add_argument("--inputs", type=Path, required=True, help="Exact archived input-only JSONL.")
    parser.add_argument("--annotations", type=Path, required=True, help="Adjudicated annotations JSON.")
    parser.add_argument("--timing-run", type=Path, help="Matching complete warm timing archive.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for report files.")
    parser.add_argument("--seed", type=int, default=0, help="Family bootstrap seed (default: 0).")


def run_command(args):
    try:
        _require(not args.output_dir.exists(), "report output directory already exists")
        quality, records = load_quality_records(args.run)
        raw_inputs = args.inputs.read_bytes()
        _require(sha256(raw_inputs).hexdigest() == quality["inputs_sha256"], "report input fingerprint")
        prompts = _read_input_rows(raw_inputs)
        _require(set(prompts) == set(quality["prompt_ids"])
                 and all(row["split"] == quality["split"] for row in prompts.values()),
                 "report input split and coverage")
        timing, timing_attempts = _read_timing(args.timing_run, quality)

        # Only the reporting command joins annotations, after checking both archives and inputs.
        raw_labels = args.annotations.read_bytes()
        labels = json.loads(raw_labels, object_pairs_hook=_unique_fields)
        configs = {DetectorConfig(**row["config"]): row["detector_id"]
                   for row in quality["configurations"].values()}
        report = score_previews({"schema_version": 1, "prompts": list(prompts.values())}, labels,
                                records, configurations=configs, split=quality["split"])
        attempts = report.pop("attempts")
        _add_workflow_counts(report["configurations"], attempts)
        pairs, draws, family_count = paired_comparisons(
            attempts, report["common_valid_previews"]["prompt_ids"],
            report["configurations"], args.seed)
        report.update(
            schema_version=1, quality_archive=_provenance(quality),
            annotations_sha256=sha256(raw_labels).hexdigest(), timing=timing,
            bootstrap={"seed": args.seed, "draws": DRAWS, "family_count": family_count,
                       "population": "all families in the archived split; count common valid previews",
                       "interval": "95% percentile, linear interpolation",
                       "difference": "left minus right, percentage points"},
            paired_differences=pairs,
        )
        _publish(args.output_dir, report, attempts, draws, timing_attempts)
    except ContractError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RecursionError):
        raise ContractError("Invalid report input, annotation, archive, or output path") from None

    print(json.dumps({"run_id": quality["run_id"], "status": "COMPLETE",
                      "attempt_count": len(attempts),
                      "common_valid_count": report["common_valid_previews"]["prompt_count"]},
                     sort_keys=True))
    return 0


def _provenance(manifest):
    fields = ("run_id", "split", "inputs_sha256", "config_sha256", "attempts_sha256",
              "software", "configurations", "attempt_count")
    return {field: manifest[field] for field in fields}


def _read_timing(directory, quality):
    if directory is None:
        return None, []
    manifest, attempts = read_archive(directory)
    matching = ("split", "inputs_sha256", "config_sha256", "software", "configurations",
                "display_context_included")
    _require(manifest["mode"] == "timing" and manifest["status"] == "COMPLETE"
             and all(manifest[field] == quality[field] for field in matching)
             and set(manifest["prompt_ids"]) <= set(quality["prompt_ids"]),
             "complete timing archive matching quality")
    by_config = defaultdict(list)
    for attempt in attempts:
        by_config[attempt["config_id"]].append(attempt)
    timings = {}
    for config_id, rows in sorted(by_config.items()):
        valid = [row for row in rows if row["status"] != "ERROR"]
        wall = sorted(row["wall_ms"] for row in valid if row["wall_ms"] is not None)
        memory = [row["peak_rss_bytes"] for row in rows if row["peak_rss_bytes"] is not None]
        errors = Counter(row["error_code"] for row in rows if row["error_code"] is not None)
        loads = [row for row in manifest["initial_loads"] if row["config_id"] == config_id]
        timings[config_id] = {
            "attempts": len(rows), "valid_previews": len(valid), "valid_timed_attempts": len(wall),
            "error_attempts": len(rows) - len(valid), "timeout_attempts": errors["TIMEOUT"],
            "errors": dict(errors), "median_ms": percentile(wall, 0.5),
            "p95_ms": percentile(wall, 0.95), "peak_observed_rss_bytes": max(memory, default=None),
            "initial_load_ms": loads[0]["wall_ms"] if loads else None,
            "loads": loads,
        }
    fields = ("subset_sha256", "prompt_ids", "attempt_timeout_seconds", "load_timeout_seconds",
              "display_context_included", "power_settings", "platform", "warmups")
    return {"archive": _provenance(manifest), "configurations": timings,
            **{field: manifest[field] for field in fields}}, attempts


def _add_workflow_counts(configurations, attempts):
    unresolved = Counter()
    errors = defaultdict(Counter)
    for row in attempts:
        unresolved[row["config_id"]] += row["unresolved_findings"]
        if row["error_code"] is not None:
            errors[row["config_id"]][row["error_code"]] += 1
    for name, summary in configurations.items():
        summary.update(unresolved_findings=unresolved[name], errors=dict(errors[name]))


def _metric_rows(report):
    for config_id, summary in report["configurations"].items():
        for scope, scores in (
            ("valid_previews", summary["valid_preview_scores"]),
            ("common_valid_previews", report["common_valid_previews"]["scores"][config_id]),
            ("all_attempts", summary["workflow"]),
        ):
            for metric, value in scores.items():
                if metric == "exposure_by_category":
                    for category, rate in value.items():
                        yield {"config_id": config_id, "scope": scope,
                               "metric": "residual_exposure", "category": category, **rate}
                else:
                    yield {"config_id": config_id, "scope": scope, "metric": metric, **value}
        for metric, bounds in summary["full_split_bounds"].items():
            for side, rate in bounds.items():
                yield {"config_id": config_id, "scope": f"full_split_{side}",
                       "metric": metric, **rate}


def _attempt_rows(attempts):
    for attempt in attempts:
        row = {field: value for field, value in attempt.items() if field != "exposure_by_category"}
        for category, counts in attempt["exposure_by_category"].items():
            row[f"{category}_exposed"] = counts["numerator"]
            row[f"{category}_sensitive"] = counts["denominator"]
        yield row


def _tradeoff(report):
    common = report["common_valid_previews"]
    rows = []
    for name, scores in common["scores"].items():
        row = {"config_id": name, "common_valid_prompts": common["prompt_count"]}
        workflow = report["configurations"][name]["workflow"]
        row["valid_previews"] = workflow["valid_preview"]["numerator"]
        row["automatically_exportable"] = workflow["automatic_export"]["numerator"]
        for metric in PRIMARY:
            value = scores[metric]
            row.update({f"{metric}_{field}": number for field, number in value.items()})
        rows.append(row)
    return rows


def _csv(directory, name, fields, rows):
    with (directory / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _publish(output, report, attempts, draws, timing_attempts):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=output.parent) as staging:
        directory = Path(staging) / "report"
        directory.mkdir()
        (directory / "summary.json").write_bytes(
            (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
             + "\n").encode("utf-8"))
        _csv(directory, "metrics.csv",
             ("config_id", "scope", "metric", "category", "numerator", "denominator", "rate"),
             _metric_rows(report))
        attempt_fields = ("prompt_id", "split", "stratum", "family_id", "run_id", "config_id",
                          "detector_id", "status", "error_code", "unresolved_findings", "safe_only",
                          "sensitive_spans", "safe_details", "exposed_spans", "damaged_safe_details",
                          "removed_codepoints")
        category_fields = tuple(f"{category}_{measure}" for category in CATEGORIES
                                for measure in ("exposed", "sensitive"))
        _csv(directory, "attempts.csv", attempt_fields + category_fields, _attempt_rows(attempts))
        _csv(directory, "paired.csv", _PAIR_FIELDS + ("prompt_count", "family_count", "evaluable_draws",
             "lower_95_pp", "upper_95_pp"), report["paired_differences"])
        _csv(directory, "bootstrap.csv", ("draw",) + _PAIR_FIELDS, draws)
        tradeoff = _tradeoff(report)
        _csv(directory, "privacy-utility.csv", tuple(tradeoff[0]), tradeoff)
        (directory / "privacy-utility.svg").write_bytes(privacy_utility_chart(tradeoff))
        if report["timing"] is not None:
            _csv(directory, "timing-attempts.csv", _TIMING_FIELDS, timing_attempts)
            latency = [{"config_id": name, **{field: summary[field] for field in _LATENCY_FIELDS[1:]}}
                       for name, summary in report["timing"]["configurations"].items()]
            _csv(directory, "warm-latency.csv", _LATENCY_FIELDS, latency)
            (directory / "warm-latency.svg").write_bytes(latency_chart(latency))
        _require(not output.exists(), "report output directory already exists")
        directory.rename(output)
