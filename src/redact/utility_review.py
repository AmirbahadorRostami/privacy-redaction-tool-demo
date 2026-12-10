"""Prepare and collect blinded utility reviews from automatic quality previews."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from secrets import token_hex
from tempfile import TemporaryDirectory

from .batch import _prompt_ids, _read_input_rows
from .batch_archive import load_quality_records
from .benchmark_validation import _choice, _fields, _load_json, _unique_fields, _version_one
from .contracts import ContractError, _require, validate
from .render import preview


_REVIEWERS = ("reviewer-1", "reviewer-2")
_RUBRIC = {
    "retained": "The output preserves the information needed to carry out the task.",
    "partly_retained": "The output supports part of the task, with some required information lost.",
    "lost": "The output lacks the information needed to carry out the task.",
}


def add_commands(commands):
    packets = commands.add_parser("utility-packets", help="Prepare two blinded utility review packets.")
    packets.add_argument("--run", type=Path, required=True, help="Complete quality archive.")
    packets.add_argument("--inputs", type=Path, required=True, help="Exact archived input-only JSONL.")
    packets.add_argument("--subset", type=Path, required=True, help="Prespecified utility subset JSON.")
    packets.add_argument("--output-dir", type=Path, required=True, help="New local packet directory.")

    ratings = commands.add_parser("utility-ratings", help="Preserve two blind submissions and agreement.")
    ratings.add_argument("--index", type=Path, required=True, help="Blind rating-index.json for the packet.")
    ratings.add_argument("--ratings", type=Path, nargs=2, required=True, help="Two completed rating files.")
    ratings.add_argument("--output-dir", type=Path, required=True, help="New local ratings directory.")


def run_command(args):
    try:
        _require(not args.output_dir.exists(), "utility output directory already exists")
        if args.command == "utility-packets":
            summary = _make_packets(args)
        else:
            summary = _capture_ratings(args)
    except ContractError:
        raise
    except (OSError, KeyError, TypeError, ValueError, AttributeError, RecursionError):
        raise ContractError("Invalid utility review input, archive, or output path") from None

    print(json.dumps(summary, sort_keys=True))
    return 0


def _make_packets(args):
    manifest, records = load_quality_records(args.run)
    raw_inputs = args.inputs.read_bytes()
    _require(sha256(raw_inputs).hexdigest() == manifest["inputs_sha256"], "utility input fingerprint")
    prompts = _read_input_rows(raw_inputs)
    split = manifest["split"]
    _require(split in ("dev", "test") and prompts.keys() == set(manifest["prompt_ids"])
             and all(row["split"] == split for row in prompts.values()), "utility input split and coverage")
    selected, subset_hash = _prompt_ids(prompts, args.subset, purpose="utility")
    if split == "test":
        strata = Counter(prompts[prompt_id]["stratum"] for prompt_id in selected)
        _require(sorted(strata.values()) == [7, 7, 8, 8], "utility test subset stratum counts")

    outputs_by_prompt = {prompt_id: [] for prompt_id in selected}
    key_items = {}
    availability = {}
    for record in records:
        if record.prompt_id not in outputs_by_prompt:
            continue
        text = prompts[record.prompt_id]["text"]
        detection = record.detection
        config = detection.config
        checked = validate(text, detection, input_revision=record.prompt_id, config=config)
        automatic = preview(text, checked, input_revision=record.prompt_id, config=config)
        available = automatic.status != "ERROR"
        _require(record.preview == automatic or (not available and record.preview is None),
                 "archived automatic preview")

        item_id = token_hex(16)
        outputs_by_prompt[record.prompt_id].append({
            "item_id": item_id, "output": automatic.rendered_text if available else None,
        })
        availability[item_id] = available
        key_items[item_id] = {"prompt_id": record.prompt_id, "config_id": config.config_id,
                              "detector_id": detection.detector_id, "status": automatic.status,
                              "error_code": automatic.error_code}

    release = {"schema_version": 1, "packet_id": token_hex(16)}
    cases_by_reviewer = {reviewer_id: [] for reviewer_id in _REVIEWERS}
    randomizer = random.SystemRandom()
    for prompt_id, outputs in outputs_by_prompt.items():
        case = {"case_id": token_hex(16), "task_instruction": prompts[prompt_id]["task_instruction"]}
        for cases in cases_by_reviewer.values():
            ordered = outputs.copy()
            randomizer.shuffle(ordered)
            cases.append({**case, "outputs": ordered})

    with _new_directory(args.output_dir) as directory:
        for reviewer_id, cases in cases_by_reviewer.items():
            reviewer = directory / reviewer_id
            reviewer.mkdir()
            identity = {**release, "reviewer_id": reviewer_id}
            _write_json(reviewer / "packet.json", {**identity, "rubric": _RUBRIC, "cases": cases})
            ratings = [{"item_id": item["item_id"], "rating": None}
                       for case in cases for item in case["outputs"] if availability[item["item_id"]]]
            _write_json(reviewer / "ratings.json", {**identity, "ratings": ratings})

        coordinator = directory / "coordinator"
        coordinator.mkdir(mode=0o700)
        _write_json(coordinator / "rating-index.json", {**release, "items": availability})
        _write_json(coordinator / "decode-key.json", {
            **release, "run_id": manifest["run_id"], "attempts_sha256": manifest["attempts_sha256"],
            "inputs_sha256": manifest["inputs_sha256"], "subset_sha256": subset_hash, "items": key_items,
        })

    return {**release, "prompt_count": len(selected), "output_count": sum(availability.values()),
            "missing_count": len(availability) - sum(availability.values())}


def _capture_ratings(args):
    index = _load_json(args.index)
    _fields(index, ("schema_version", "packet_id", "items"), "utility rating index fields")
    _version_one(index)
    packet_id = index["packet_id"]
    _opaque_id(packet_id, "utility packet ID")
    items = index["items"]
    _require(type(items) is dict and bool(items), "utility rating index items")
    for item_id, available in items.items():
        _opaque_id(item_id, "utility item ID")
        _require(type(available) is bool, "utility rating index availability")
    expected = {item_id for item_id, available in items.items() if available}

    submissions = {}
    for path in args.ratings:
        raw = path.read_bytes()
        reviewer_id, ratings = _read_ratings(raw, packet_id, expected)
        _require(reviewer_id not in submissions, "two distinct utility reviewers")
        submissions[reviewer_id] = (raw, ratings)

    first, second = _REVIEWERS
    left, right = submissions[first][1], submissions[second][1]
    disagreements = [{"item_id": item_id, first: left[item_id], second: right[item_id]}
                     for item_id in sorted(expected) if left[item_id] != right[item_id]]
    paired = len(expected)
    agreed = paired - len(disagreements)
    agreement = {"agreed": agreed, "paired": paired, "rate": agreed / paired if paired else None}
    missing = sorted(items.keys() - expected)
    summary = {"schema_version": 1, "packet_id": packet_id, "agreement": agreement,
               "missing_item_ids": missing, "disagreements": disagreements}

    with _new_directory(args.output_dir) as directory:
        for reviewer_id, (raw, _) in submissions.items():
            (directory / f"{reviewer_id}.json").write_bytes(raw)
        _write_json(directory / "agreement.json", summary)
    return {"packet_id": packet_id, "agreement": agreement, "missing_count": len(missing)}


def _read_ratings(raw, packet_id, expected):
    submission = json.loads(raw, object_pairs_hook=_unique_fields)
    _fields(submission, ("schema_version", "packet_id", "reviewer_id", "ratings"), "utility submission fields")
    _version_one(submission)
    _require(submission["packet_id"] == packet_id, "utility submission packet ID")
    reviewer_id = submission["reviewer_id"]
    _choice(reviewer_id, _REVIEWERS, "utility reviewer ID")
    rows = submission["ratings"]
    _require(type(rows) is list, "utility ratings list")
    ratings = {}
    for row in rows:
        _fields(row, ("item_id", "rating"), "utility rating fields")
        item_id = row["item_id"]
        _opaque_id(item_id, "utility item ID")
        _require(item_id in expected and item_id not in ratings, "unique available utility item ID")
        _choice(row["rating"], _RUBRIC, "utility rating")
        ratings[item_id] = row["rating"]
    _require(ratings.keys() == expected, "complete utility rating coverage")
    return reviewer_id, ratings


def _opaque_id(value, field):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{32}", value) is not None, field)


def _write_json(path, value):
    serialized = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_bytes(serialized.encode("utf-8"))


@contextmanager
def _new_directory(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".utility-", dir=output.parent) as staging:
        directory = Path(staging) / "result"
        directory.mkdir(mode=0o700)
        yield directory
        _require(not output.exists(), "utility output directory already exists")
        directory.rename(output)
