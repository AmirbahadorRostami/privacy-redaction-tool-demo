"""Run the automatic pipeline on benchmark exports with no annotation inputs."""
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import subprocess
from pathlib import Path

from .batch_archive import ArchiveWriter, archive_summary, quality_payload, schedules
from .batch_worker import DetectorWorker
from .benchmark_validation import (_INPUT_FIELDS, _fields, _load_json, _read_prompts,
                                   _unique_fields, _version_one)
from .contracts import ContractError, DetectorConfig, RunRecord, _finite_number, _require
from .pipeline import DETECTOR_IDS, make_config
from .policy import load_policy

# Keep the pilot-verified smoke-02 text available in installed copies.
WARMUP_TEXT = "My personal email is maya@example.com. Rewrite my request politely."


@dataclass(frozen=True)
class DetectorSpec:
    detector_id: str
    config: DetectorConfig
    backend: str
    model: Path | None = None
    assets: Path | None = None


def _file_hash(path):
    try:
        return sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _local_path(parent, item, field):
    _require(type(item) is str and bool(item.strip()), field)
    return (parent / item).resolve()


def _plan(path):
    raw = path.read_bytes()
    document = json.loads(raw, object_pairs_hook=_unique_fields)
    _fields(document, ("schema_version", "policy", "detectors", "power_settings",
                       "attempt_timeout_seconds", "load_timeout_seconds"), "run config fields")
    _version_one(document)
    policy = load_policy(_local_path(path.parent, document["policy"], "policy path"))
    for field in ("attempt_timeout_seconds", "load_timeout_seconds"):
        value = document[field]
        _require(_finite_number(value) and value > 0, field)
    power = document["power_settings"]
    _require(type(power) is str and bool(power.strip()), "power settings")

    detectors = document["detectors"]
    _require(type(detectors) is list and bool(detectors), "run detector list")
    specs = {}
    for item in detectors:
        _fields(item, ("id",), "detector fields", ("model", "assets", "device"))
        detector_id = item["id"]
        _require(detector_id in DETECTOR_IDS, "batch detector")
        config = make_config(detector_id, policy)
        if detector_id == "rules":
            _fields(item, ("id",), "rules detector fields")
            spec = DetectorSpec(detector_id, config, "rules")
        else:
            _fields(item, ("id", "model", "assets"), "model detector fields",
                    ("device",) if detector_id == "laya-base" else ())
            backend = item.get("device", "mps") if detector_id == "laya-base" else "metal"
            _require(backend in ("mps", "cpu", "metal"), "model backend")
            if detector_id == "laya-base":
                _require(backend in ("mps", "cpu"), "Laya backend")
                if backend == "cpu":
                    config = replace(config, config_id="laya-base-cpu")
            spec = DetectorSpec(detector_id, config, backend,
                                _local_path(path.parent, item["model"], "model path"),
                                _local_path(path.parent, item["assets"], "asset inventory path"))
        _require(config.config_id not in specs, "duplicate configuration ID")
        specs[config.config_id] = spec
    return document, policy, specs, sha256(raw).hexdigest()


def _read_input_rows(raw):
    rows = [json.loads(line, object_pairs_hook=_unique_fields) for line in raw.splitlines()]
    for row in rows:
        _fields(row, _INPUT_FIELDS, "input-only benchmark fields")
    return _read_prompts({"schema_version": 1, "prompts": rows}, require_split=True)


def _inputs(path, split, policy):
    raw = path.read_bytes()
    by_id = _read_input_rows(raw)
    rows = by_id.values()
    _require(all(row["split"] == split for row in rows), "benchmark input split")
    _require(all((row["policy_id"], row["policy_revision"]) ==
                 (policy.policy_id, policy.revision) for row in rows), "benchmark input policy")
    return by_id, sha256(raw).hexdigest()


def _prompt_ids(rows, subset, *, purpose="timing"):
    if subset is None:
        return sorted(rows), None
    raw = subset.read_bytes()
    document = json.loads(raw, object_pairs_hook=_unique_fields)
    _fields(document, ("schema_version", "prompt_ids"), f"{purpose} subset fields")
    _version_one(document)
    ids = document["prompt_ids"]
    _require(type(ids) is list and bool(ids) and all(type(key) is str and key in rows for key in ids)
             and len(ids) == len(set(ids)), f"unique {purpose} subset prompt IDs")
    return ids, sha256(raw).hexdigest()


def _software():
    source = Path(__file__).resolve().parent
    lockfile = source.parent.parent / "uv.lock"
    try:
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    hashes = {str(path.relative_to(source)): _file_hash(path) for path in sorted(source.rglob("*.py"))}
    return {"git_revision": revision, "source_sha256": hashes, "lockfile_sha256": _file_hash(lockfile)}


def _package_version(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _configuration(spec):
    details = {"detector_id": spec.detector_id, "config": asdict(spec.config),
               "backend": spec.backend, "asset_inventory_sha256": None, "asset_sha256": {}}
    if spec.detector_id == "laya-base":
        from .laya_runtime import PINNED_SHA256
        from .detectors.laya import HEAD_MAX_LEN, MAX_LEN

        details.update(asset_sha256=PINNED_SHA256, package_version=_package_version("laya"),
                       max_len=MAX_LEN, head_max_len=HEAD_MAX_LEN,
                       torch_version=_package_version("torch"))
    if spec.detector_id == "qwen":
        from .qwen_runtime import CONTEXT_TOKENS, MODEL_FILENAME, MODEL_SHA256, OUTPUT_TOKENS, TEMPLATE_SHA256

        details.update(asset_sha256={MODEL_FILENAME: MODEL_SHA256}, context_tokens=CONTEXT_TOKENS,
                       output_tokens=OUTPUT_TOKENS, template_sha256=TEMPLATE_SHA256, seed=0,
                       package_version=_package_version("llama-cpp-python"))
    if spec.assets is not None:
        details["asset_inventory_sha256"] = _file_hash(spec.assets)
    return details


def _manifest(args, options, specs, prompt_ids, config_hash, inputs_hash, subset_hash):
    return {
        "schema_version": 1, "run_id": args.run_dir.name, "mode": args.command, "split": args.split,
        "status": "RUNNING", "started_at": datetime.now(timezone.utc).isoformat(),
        "config_sha256": config_hash, "inputs_sha256": inputs_hash, "subset_sha256": subset_hash,
        "configurations": {name: _configuration(spec) for name, spec in specs.items()},
        "detector_order": list(specs), "prompt_ids": prompt_ids,
        "expected_attempts": len(specs) * len(prompt_ids) * (3 if args.command == "timing" else 1),
        "attempt_timeout_seconds": options["attempt_timeout_seconds"],
        "load_timeout_seconds": options["load_timeout_seconds"],
        "display_context_included": False, "power_settings": options["power_settings"],
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "python": platform.python_version()},
        "software": _software(), "initial_loads": [], "warmups": [],
    }


def _load(worker, config_id, manifest, archive):
    error, wall_ms, memory = worker.start(manifest["load_timeout_seconds"])
    manifest["initial_loads"].append({"config_id": config_id, "error_code": error,
                                      "wall_ms": wall_ms, "peak_rss_bytes": memory})
    archive.checkpoint()
    return error


def _warm(worker, config_id, manifest, archive):
    detection, preview, wall_ms, memory = worker.attempt(
        "batch-warmup", WARMUP_TEXT, manifest["attempt_timeout_seconds"])
    manifest["warmups"].append({
        "config_id": config_id, "error_code": detection.error_code,
        "status": preview.status if preview is not None else "ERROR",
        "wall_ms": wall_ms, "peak_rss_bytes": memory,
    })
    archive.checkpoint()
    return detection.error_code


def _execute(run_dir, manifest, workers, rows):
    mode = manifest["mode"]
    order = manifest["detector_order"]
    blocked = {}
    with ArchiveWriter(run_dir, manifest) as archive, ExitStack() as cleanup:
        for config_id in order:
            worker = workers[config_id]
            cleanup.callback(worker.close)
            error = _load(worker, config_id, manifest, archive)
            if error is None and mode == "timing":
                error = _warm(worker, config_id, manifest, archive)
            if error is not None:
                blocked[config_id] = error

        for config_id, prompt_id, repetition in schedules(mode, order, manifest["prompt_ids"]):
            worker = workers[config_id]
            text = rows[prompt_id]["text"]
            if config_id in blocked:
                detection = worker.error(prompt_id, text, blocked[config_id])
                preview, wall_ms, memory = None, None, None
            else:
                detection, preview, wall_ms, memory = worker.attempt(
                    prompt_id, text, manifest["attempt_timeout_seconds"])
            if mode == "evaluate":
                record = RunRecord(manifest["run_id"], prompt_id, detection,
                                   preview if detection.status != "ERROR" else None)
                payload = quality_payload(record, wall_ms, memory)
            else:
                payload = {"run_id": manifest["run_id"], "config_id": config_id,
                           "prompt_id": prompt_id, "repetition": repetition,
                           "wall_ms": wall_ms, "peak_rss_bytes": memory,
                           "status": preview.status if preview is not None else "ERROR",
                           "error_code": detection.error_code}
            archive.append(payload)
            if wall_ms is not None and preview is None:
                # A deadline or crash ended the process. Recover for the next attempt.
                error = _load(worker, config_id, manifest, archive)
                if error is None and mode == "timing":
                    error = _warm(worker, config_id, manifest, archive)
                if error is not None:
                    blocked[config_id] = error


def add_commands(commands):
    for name, help_text in (
        ("evaluate", "Archive automatic previews from a benchmark input export."),
        ("timing", "Run three serial warm repetitions on a prespecified subset."),
    ):
        parser = commands.add_parser(name, help=help_text)
        parser.add_argument("--split", choices=("dev", "test"), required=True)
        parser.add_argument("--config", type=Path, required=True)
        parser.add_argument("--inputs", type=Path, required=True)
        parser.add_argument("--run-dir", type=Path, required=True)
        if name == "timing":
            parser.add_argument("--subset", type=Path, required=True)
    archive = commands.add_parser("archive", help="Verify and summarize an existing run archive.")
    archive.add_argument("--run-dir", type=Path, required=True)


def run_command(args):
    if args.command == "archive":
        result = archive_summary(args.run_dir)
    else:
        try:
            options, policy, specs, config_hash = _plan(args.config)
            rows, inputs_hash = _inputs(args.inputs, args.split, policy)
            prompt_ids, subset_hash = _prompt_ids(rows, getattr(args, "subset", None))
            manifest = _manifest(args, options, specs, prompt_ids, config_hash, inputs_hash, subset_hash)
            workers = {key: DetectorWorker(spec, policy) for key, spec in specs.items()}
            _execute(args.run_dir, manifest, workers, rows)
        except FileExistsError:
            raise ContractError("Run directory already exists") from None
        except (OSError, ValueError, RecursionError) as error:
            if isinstance(error, ContractError):
                raise
            raise ContractError("Invalid batch configuration, input, or archive path") from None
        result = archive_summary(args.run_dir)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "COMPLETE" else 1
