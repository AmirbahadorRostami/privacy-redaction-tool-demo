"""Read explicit local policy files without importing a model runtime.

Revision is SHA-256 of exact UTF-8 file bytes. Pin both ID and revision when
replaying a frozen configuration; the version label alone cannot detect edits.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from .contracts import ACTIONS, CATEGORIES, ContractError, DetectorConfig, _require, _utf8


@dataclass(frozen=True)
class Policy:
    policy_id: str
    version: str
    revision: str
    categories: tuple[str, ...]
    actions: tuple[str, ...]
    instruction_text: str

    def validate_config(self, config: DetectorConfig) -> None:
        _require(type(config) is DetectorConfig, "config")
        _require(config.policy_id == self.policy_id and config.policy_revision == self.revision,
                 "stale policy configuration")


def _unique_fields(pairs):
    result = {}
    for name, value in pairs:
        _require(name not in result, "duplicate policy field")
        result[name] = value
    return result


def load_policy(path: str | Path, *, expected_policy_id: str | None = None,
                expected_revision: str | None = None) -> Policy:
    """Load strict schema v1; reject stale pins and expose no file/content in errors.

    Policy instructions are data approved by humans, never executable code.
    Loader validation establishes structure, not renewed policy approval.
    """
    try:
        raw = Path(path).read_bytes()
        document = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields)
    except (OSError, UnicodeError, ValueError, TypeError):
        raise ContractError("Invalid policy file") from None
    _require(type(document) is dict, "policy object")
    _require(set(document) == {"schema_version", "policy_id", "version", "categories",
                              "actions", "instruction_text"}, "policy fields")
    _require(document["schema_version"] == "1", "policy schema version")
    version = document["version"]
    _require(type(version) is str and re.fullmatch(r"[0-9]+\.[0-9]+", version) is not None,
             "policy version")
    policy_id = document["policy_id"]
    _require(policy_id == f"privacy-policy-v{version}", "policy ID")
    _require(document["categories"] == list(CATEGORIES), "policy categories")
    _require(document["actions"] == list(ACTIONS), "policy actions")
    instructions = document["instruction_text"]
    _require(type(instructions) is str and bool(instructions.strip()), "policy instructions")
    _utf8(instructions, "policy instructions")
    revision = sha256(raw).hexdigest()
    if expected_policy_id is not None:
        _require(expected_policy_id == policy_id, "stale policy ID")
    if expected_revision is not None:
        _require(expected_revision == revision, "stale policy revision")
    return Policy(policy_id, version, revision, CATEGORIES, ACTIONS, instructions)
