"""Acceptance checks for asset inventory structure, using fictional metadata only."""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]


def test_asset_inventory_schema_is_available():
    assert (ROOT / "config" / "assets.schema.json").is_file()


@pytest.fixture
def validator():
    path = ROOT / "config" / "assets.schema.json"
    assert path.is_file(), "The scaffold must supply a versioned asset inventory schema"
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@pytest.fixture
def inventory():
    return {"schema_version": "1", "assets": [{
        "asset_id": "fictional-model", "kind": "model",
        "source": "https://example.com/fictional-model",
        "revision": "fictional-immutable-revision", "filename": "model-assets/fictional.bin",
        "license": "LicenseRef-Fictional", "sha256": "a" * 64,
    }]}


def test_empty_initial_inventory_is_valid(validator):
    document = json.loads((ROOT / "config" / "assets.json").read_text(encoding="utf-8"))
    validator.validate(document)
    assert document["assets"] == []


def test_complete_fictional_inventory_is_valid(validator, inventory):
    validator.validate(inventory)


@pytest.mark.parametrize("field", ["revision", "license", "sha256"])
def test_provenance_fields_are_required(validator, inventory, field):
    del inventory["assets"][0][field]
    assert not validator.is_valid(inventory)


@pytest.mark.parametrize("value", ["", "abc", "g" * 64, "A" * 64, "a" * 63, "a" * 65, "a" * 64 + "\n"])
def test_sha256_requires_exact_lowercase_hex(validator, inventory, value):
    inventory["assets"][0]["sha256"] = value
    assert not validator.is_valid(inventory)


@pytest.mark.parametrize("field", ["asset_id", "source", "revision", "filename", "license"])
def test_metadata_cannot_be_blank(validator, inventory, field):
    inventory["assets"][0][field] = " "
    assert not validator.is_valid(inventory)


def test_unknown_asset_fields_are_rejected(validator, inventory):
    changed = copy.deepcopy(inventory)
    changed["assets"][0]["prompt"] = "fictional text"
    assert not validator.is_valid(changed)
