"""Exercise the study selection using an input-only fictional export."""
from collections import Counter
from hashlib import sha256
import json

import pytest


@pytest.fixture
def test_inputs():
    return [
        {
            "prompt_id": f"{stratum}-{family:02d}-{variant}",
            "family_id": f"{stratum}-{family:02d}",
            "source_group_id": f"{stratum}-{family:02d}",
            "stratum": stratum,
            "split": "test",
            "text": f"Summarize fictional workshop {stratum} {family}.{variant}.",
            "task_instruction": "Summarize the fictional workshop.",
            "policy_id": "privacy-policy-v1.0",
            "policy_revision": "a" * 64,
        }
        for stratum in ("sensitive", "lookalike", "mixed", "formatting")
        for family in range(10)
        for variant in range(5)
    ]


def test_balanced_subsets_are_deterministic_and_use_distinct_utility_families(test_inputs):
    from redact.study_subsets import select_subsets

    timing, utility = select_subsets(test_inputs)
    assert select_subsets(reversed(test_inputs)) == (timing, utility)

    by_id = {row["prompt_id"]: row for row in test_inputs}
    timing_rows = [by_id[prompt_id] for prompt_id in timing]
    utility_rows = [by_id[prompt_id] for prompt_id in utility]

    assert len(set(timing)) == len(timing) == 60
    for stratum in ("sensitive", "lookalike", "mixed", "formatting"):
        family_counts = Counter(row["family_id"] for row in timing_rows if row["stratum"] == stratum)
        assert sorted(family_counts.values()) == [1] * 5 + [2] * 5
    assert Counter(row["stratum"] for row in timing_rows) == dict.fromkeys(
        ("sensitive", "lookalike", "mixed", "formatting"), 15
    )
    assert len(set(utility)) == len(utility) == 30
    assert len({row["family_id"] for row in utility_rows}) == 30
    assert Counter(row["stratum"] for row in utility_rows) == {
        "sensitive": 8, "lookalike": 8, "mixed": 7, "formatting": 7,
    }
    assert (timing[0], utility[0]) == ("formatting-01-0", "lookalike-09-2")


def test_selection_requires_the_complete_family_layout(test_inputs):
    from redact.contracts import ContractError
    from redact.study_subsets import select_subsets

    with pytest.raises(ContractError, match="10 families of five"):
        select_subsets(test_inputs[:-1])


def test_command_pins_source_and_writes_compatible_subsets_once(test_inputs, tmp_path, monkeypatch):
    from redact.batch import _prompt_ids, _read_input_rows
    from redact import study_subsets

    source = tmp_path / "test-inputs.jsonl"
    raw = "".join(json.dumps(row) + "\n" for row in test_inputs).encode("utf-8")
    source.write_bytes(raw)
    output = tmp_path / "subsets"
    arguments = ["--inputs", str(source), "--output-dir", str(output)]

    assert study_subsets.main(arguments) == 2
    assert not output.exists()

    monkeypatch.setattr(study_subsets, "APPROVED_INPUT_SHA256", sha256(raw).hexdigest())
    assert study_subsets.main(arguments) == 0
    rows = _read_input_rows(raw)
    timing, timing_hash = _prompt_ids(rows, output / "timing-subset.json")
    utility, utility_hash = _prompt_ids(rows, output / "utility-subset.json", purpose="utility")
    assert (timing, utility) == study_subsets.select_subsets(test_inputs)
    lock = json.loads((output / "subset-fingerprints.json").read_bytes())
    assert lock["inputs_sha256"] == sha256(raw).hexdigest()
    assert lock["timing_subset_sha256"] == timing_hash
    assert lock["utility_subset_sha256"] == utility_hash
    assert study_subsets.main(arguments) == 2
    assert (output / "timing-subset.json").is_file()
