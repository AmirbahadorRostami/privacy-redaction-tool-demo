"""Validate benchmark splits and human annotation artifacts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from os import link
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import unicodedata

from .contracts import ACTIONS, CATEGORIES, ContractError, _hash, _require, _utf8

SPLITS = ("dev", "test", "train")
STRATA = ("sensitive", "lookalike", "mixed", "formatting")
_INPUT_FIELDS = (
    "prompt_id", "family_id", "source_group_id", "stratum", "split", "text",
    "task_instruction", "policy_id", "policy_revision",
)
_CURATION_FIELDS = ("template_ids", "related_prompt_ids", "source_text_sha256")
_SHINGLE_SIZE = 4
_NEAR_DUPLICATE_JACCARD = 0.8


def _fields(record, required, field, optional=()):
    _require(type(record) is dict and set(required) <= record.keys()
             and record.keys() <= set(required) | set(optional), field)


def _choice(value, choices, field):
    _require(type(value) is str and value in choices, field)


def _identifier(value, field):
    _require(type(value) is str and re.fullmatch(r"[A-Za-z0-9_.:/@-]+", value) is not None, field)


def _identifiers(values, field):
    _require(type(values) is list, f"{field} list")
    for value in values:
        _identifier(value, field)
    _require(len(set(values)) == len(values), f"duplicate {field}")


def _nonblank(value, field):
    _utf8(value, field)
    _require(bool(value.strip()), field)


def _version_one(document):
    _require(type(document["schema_version"]) is int and document["schema_version"] == 1,
             "schema version")


def _read_prompts(document, *, require_split):
    _fields(document, ("schema_version", "prompts"), "prompt manifest fields")
    _version_one(document)
    prompts = document["prompts"]
    _require(type(prompts) is list and bool(prompts), "prompt list")
    required = _INPUT_FIELDS if require_split else tuple(k for k in _INPUT_FIELDS if k != "split")
    optional = _CURATION_FIELDS if require_split else (*_CURATION_FIELDS, "split")
    by_id = {}
    family_strata = {}
    for row in prompts:
        if type(row) is dict and require_split:
            _require("split" in row, "split")
        _fields(row, required, "prompt fields", optional)
        for key in ("prompt_id", "family_id", "source_group_id", "policy_id"):
            _identifier(row[key], key)
        _hash(row["policy_revision"], "policy revision")
        _nonblank(row["text"], "prompt text")
        _nonblank(row["task_instruction"], "task instruction")
        if "split" in row:
            _choice(row["split"], SPLITS, "split")
        _choice(row["stratum"], STRATA, "stratum")
        _require(family_strata.setdefault(row["family_id"], row["stratum"]) == row["stratum"],
                 "family stratum")
        _identifiers(row.get("template_ids", []), "template ID")
        _identifiers(row.get("related_prompt_ids", []), "related prompt ID")
        if "source_text_sha256" in row:
            _hash(row["source_text_sha256"], "original source text hash")
        prompt_id = row["prompt_id"]
        _require(prompt_id not in by_id, "duplicate prompt ID")
        by_id[prompt_id] = row
    for prompt_id, row in by_id.items():
        for other in row.get("related_prompt_ids", []):
            _require(other in by_id, "unknown related prompt")
            _require(other != prompt_id, "related prompt self link")
    return by_id


def _normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _groups(by_id):
    parent = {key: key for key in by_id}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(left, right):
        parent[root(left)] = root(right)

    anchor_owner = {}
    shingles = {}
    for key, row in by_id.items():
        passage = _normalized(row["text"].removeprefix(row["task_instruction"] + "\n\n"))
        anchors = [
            ("family", row["family_id"]), ("source group", row["source_group_id"]),
            ("text", _normalized(row["text"])), ("text", passage),
            *(("template", template) for template in row.get("template_ids", [])),
        ]
        if "source_text_sha256" in row:
            anchors.append(("source digest", row["source_text_sha256"]))
        for anchor in anchors:
            if anchor[1]:
                join(key, anchor_owner.setdefault(anchor, key))
        for other in row.get("related_prompt_ids", []):
            join(key, other)
        if len(passage) >= _SHINGLE_SIZE:
            shingles[key] = {passage[i:i + _SHINGLE_SIZE]
                             for i in range(len(passage) - _SHINGLE_SIZE + 1)}

    for left, right in combinations(shingles, 2):
        if root(left) == root(right):
            continue
        a, b = shingles[left], shingles[right]
        if min(len(a), len(b)) / max(len(a), len(b)) < _NEAR_DUPLICATE_JACCARD:
            continue
        shared = len(a & b)
        if shared / (len(a) + len(b) - shared) >= _NEAR_DUPLICATE_JACCARD:
            join(left, right)

    groups = defaultdict(list)
    for key in sorted(by_id):
        groups[root(key)].append(key)
    return sorted(groups.values())


def group_prompts(document):
    """Group candidates before assigning benchmark splits."""
    return _groups(_read_prompts(document, require_split=False))


def _validated_splits(document):
    by_id = _read_prompts(document, require_split=True)
    groups = _groups(by_id)
    for group in groups:
        first = group[0]
        first_split = by_id[first]["split"]
        for key in group[1:]:
            if by_id[key]["split"] != first_split:
                raise ContractError(f"Invalid cross-split group for prompt IDs {first} and {key}")
    return by_id, len(groups)


def validate_benchmark(document):
    """Validate split integrity and count prompts at each review level."""
    return _prompt_report(*_validated_splits(document))


def _prompt_report(by_id, group_count):
    rows = by_id.values()
    families = {row["family_id"]: row for row in rows}
    split_strata = defaultdict(Counter)
    family_split_strata = defaultdict(Counter)
    for row in rows:
        split_strata[row["split"]][row["stratum"]] += 1
    for row in families.values():
        family_split_strata[row["split"]][row["stratum"]] += 1
    return {
        "prompts": len(rows),
        "groups": group_count,
        "families": len(families),
        "by_family": dict(Counter(row["family_id"] for row in rows)),
        "by_split": dict(Counter(row["split"] for row in rows)),
        "by_stratum": dict(Counter(row["stratum"] for row in rows)),
        "by_split_and_stratum": {split: dict(counts) for split, counts in split_strata.items()},
        "families_by_split_and_stratum": {
            split: dict(counts) for split, counts in family_split_strata.items()
        },
    }


_ANNOTATION_FIELDS = ("schema_version", "kind", "policy_id", "policy_revision", "examples")
_EXAMPLE_FIELDS = (
    "prompt_id", "text_sha256", "task_instruction_sha256", "reviewed", "spans", "safe_details",
)
_LOCATION_FIELDS = ("start", "end", "quote")


def _text_digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _validate_location(item, text):
    start, end = item["start"], item["end"]
    _require(type(start) is int and type(end) is int and 0 <= start < end <= len(text),
             "annotation span bounds")
    _require(type(item["quote"]) is str and text[start:end] == item["quote"],
             "annotation span evidence")
    return start, end


def _overlaps(left, right):
    return left[0] < right[1] and right[0] < left[1]


def _validate_example_spans(example, text, *, adjudicated):
    spans, details = example["spans"], example["safe_details"]
    _require(type(spans) is list, "annotation spans")
    _require(type(details) is list, "safe-detail spans")

    seen = set()
    decisions = []
    for span in spans:
        _fields(span, (*_LOCATION_FIELDS, "category", "action"), "annotation span fields")
        start, end = _validate_location(span, text)
        _choice(span["category"], CATEGORIES, "annotation category")
        _choice(span["action"], ACTIONS, "annotation action")
        identity = (start, end, span["category"])
        _require(identity not in seen, "duplicate annotation span")
        seen.add(identity)
        decisions.append(((start, end), span["action"]))

    if adjudicated:
        for (left, left_action), (right, right_action) in combinations(decisions, 2):
            _require(left_action == right_action or not _overlaps(left, right),
                     "conflicting adjudicated spans")

    protected = [bounds for bounds, action in decisions if action in ("REDACT", "REVIEW")]

    seen_details = set()
    for detail in details:
        _fields(detail, (*_LOCATION_FIELDS, "rationale"), "safe-detail fields")
        start, end = _validate_location(detail, text)
        _nonblank(detail["rationale"], "safe-detail rationale")
        _require((start, end) not in seen_details, "duplicate safe-detail span")
        seen_details.add((start, end))
        _require(not any(_overlaps((start, end), bounds) for bounds in protected),
                 "safe detail overlaps protected span")


def _category_counts():
    return Counter(dict.fromkeys(CATEGORIES, 0))


def _annotation_report(by_id, annotations):
    _require(type(annotations) is dict, "annotation bundle")
    kind = annotations.get("kind")
    _choice(kind, ("independent", "adjudicated"), "annotation kind")
    owner_field = "reviewer_id" if kind == "independent" else "reviewer_ids"
    _fields(annotations, (*_ANNOTATION_FIELDS, owner_field), "annotation bundle fields")
    _version_one(annotations)
    _identifier(annotations["policy_id"], "annotation policy ID")
    _hash(annotations["policy_revision"], "annotation policy revision")
    owners = annotations[owner_field]
    if kind == "independent":
        _identifier(owners, "reviewer ID")
    else:
        _identifiers(owners, "reviewer ID")
        _require(len(owners) == 2, "two original reviewers")

    examples = annotations["examples"]
    _require(type(examples) is list and bool(examples), "annotation examples")
    fields = _EXAMPLE_FIELDS if kind == "independent" else (*_EXAMPLE_FIELDS, "rationale")
    seen = set()
    categories = _category_counts()
    actions = Counter(dict.fromkeys(ACTIONS, 0))
    split_categories = defaultdict(_category_counts)
    safe_details = 0

    for example in examples:
        _fields(example, fields, "annotation example fields")
        prompt_id = example["prompt_id"]
        _identifier(prompt_id, "annotation prompt ID")
        _require(prompt_id in by_id, "unknown annotation prompt")
        _require(prompt_id not in seen, "duplicate annotation prompt")
        seen.add(prompt_id)
        row = by_id[prompt_id]
        _require(example["reviewed"] is True, "reviewed annotation")
        _require(all(annotations[field] == row[field] for field in ("policy_id", "policy_revision")),
                 "annotation policy mismatch")
        _hash(example["text_sha256"], "annotation source hash")
        _require(example["text_sha256"] == _text_digest(row["text"]), "stale annotation source")
        _hash(example["task_instruction_sha256"], "annotation task instruction hash")
        _require(example["task_instruction_sha256"] == _text_digest(row["task_instruction"]),
                 "stale annotation task instruction")
        if kind == "adjudicated":
            _nonblank(example["rationale"], "adjudication rationale")
        _validate_example_spans(example, row["text"], adjudicated=kind == "adjudicated")
        span_categories = Counter(span["category"] for span in example["spans"])
        categories.update(span_categories)
        split_categories[row["split"]].update(span_categories)
        actions.update(span["action"] for span in example["spans"])
        safe_details += len(example["safe_details"])

    return {
        "kind": kind,
        owner_field: owners,
        "examples": len(examples),
        "safe_details": safe_details,
        "by_category": dict(categories),
        "by_action": dict(actions),
        "by_split_and_category": {split: dict(counts) for split, counts in split_categories.items()},
    }


def validate_annotations(prompts, annotations):
    """Validate one human annotation bundle and report its coverage."""
    by_id, _ = _validated_splits(prompts)
    return _annotation_report(by_id, annotations)


def _unique_fields(pairs):
    fields = dict(pairs)
    _require(len(fields) == len(pairs), "duplicate benchmark JSON field")
    return fields


def _load_json(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream, object_pairs_hook=_unique_fields)
    except (OSError, ValueError, RecursionError):
        raise ContractError("Invalid benchmark JSON file") from None


def _publish(path, payload):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent) as stream:
        stream.write(payload)
        stream.flush()
        # A second writer cannot replace a published artifact.
        link(stream.name, path)


def _template(rows, reviewer):
    _identifier(reviewer, "reviewer ID")
    policies = {(row["policy_id"], row["policy_revision"]) for row in rows}
    _require(len(policies) == 1, "single annotation policy")
    policy_id, policy_revision = policies.pop()
    return {
        "schema_version": 1, "kind": "independent", "reviewer_id": reviewer,
        "policy_id": policy_id, "policy_revision": policy_revision,
        "examples": [{
            "prompt_id": row["prompt_id"], "text_sha256": _text_digest(row["text"]),
            "task_instruction_sha256": _text_digest(row["task_instruction"]),
            "reviewed": False, "spans": [], "safe_details": [],
        } for row in rows],
    }


def _run_command(args):
    prompts = _load_json(args.prompts)
    if args.command == "groups":
        return {"groups": group_prompts(prompts)}

    by_id, group_count = _validated_splits(prompts)
    if args.command == "validate":
        report = _prompt_report(by_id, group_count)
        if args.labels:
            report["annotations"] = [_annotation_report(by_id, _load_json(path))
                                     for path in args.labels]
        return report

    rows = [by_id[key] for key in sorted(by_id) if by_id[key]["split"] == args.split]
    _require(bool(rows), "prompts for requested split")
    if args.command == "export-inputs":
        payload = "".join(json.dumps({key: row[key] for key in _INPUT_FIELDS}, ensure_ascii=False)
                          + "\n" for row in rows)
        _publish(args.output, payload)
        return {"prompts": len(rows)}

    if args.command == "annotation-template":
        annotations = _template(rows, args.reviewer)
    else:
        annotations = _load_json(args.labels)
        _annotation_report(by_id, annotations)
        keys = {row["prompt_id"] for row in rows}
        selected = [example for example in annotations["examples"] if example["prompt_id"] in keys]
        _require(bool(selected), "annotations for requested split")
        annotations = {**annotations, "examples": selected}
    _publish(args.output, json.dumps(annotations, ensure_ascii=False, indent=2) + "\n")
    return {"examples": len(annotations["examples"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate and export local benchmark artifacts.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {
        "groups": "Find candidate groups before split allocation.",
        "validate": "Validate splits and optionally validate explicit annotation files.",
        "export-inputs": "Write the detector-input records for a split.",
        "annotation-template": "Write unreviewed annotation entries for one reviewer.",
        "export-labels": "Validate and write one review or adjudication file for a split.",
    }
    for name, help_text in commands.items():
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--prompts", type=Path, required=True)
        if name == "validate":
            command.add_argument("--labels", type=Path, action="append")
        if name in ("export-inputs", "annotation-template", "export-labels"):
            command.add_argument("--split", choices=SPLITS, required=True)
            command.add_argument("--output", type=Path, required=True)
        if name == "annotation-template":
            command.add_argument("--reviewer", required=True)
        if name == "export-labels":
            command.add_argument("--labels", type=Path, required=True)
    try:
        result = _run_command(parser.parse_args(argv))
    except ContractError as exc:
        print(exc, file=sys.stderr)
        return 1
    except FileExistsError:
        print("Output already exists", file=sys.stderr)
        return 1
    except OSError:
        print("Unable to write benchmark output", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
