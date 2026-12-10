"""Select the prespecified timing and utility study subsets."""
import argparse
from collections import defaultdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .batch import _read_input_rows
from .benchmark_validation import STRATA
from .contracts import ContractError, _require


APPROVED_INPUT_SHA256 = "a024185c604400a767de0be6919a6a0baaa6dcbe9006be9f28fba14f07703c6d"
SELECTION_VERSION = "H08-v1"
UTILITY_QUOTAS = dict(zip(STRATA, (8, 8, 7, 7), strict=True))


def _rank(purpose, identifier):
    digest = sha256(f"{SELECTION_VERSION}|{purpose}|{identifier}".encode("utf-8"))
    return digest.hexdigest(), identifier


def select_subsets(rows):
    """Choose ordered ID lists from validated input-only benchmark rows."""
    families = {stratum: defaultdict(list) for stratum in STRATA}
    for row in rows:
        _require(row["split"] == "test", "H08 requires the held-out input split")
        families[row["stratum"]][row["family_id"]].append(row["prompt_id"])

    timing = []
    utility = []
    for stratum, groups in families.items():
        _require(len(groups) == 10 and all(len(ids) == 5 for ids in groups.values()),
                 f"H08 requires 10 families of five prompts in {stratum}")
        extra_families = set(sorted(groups, key=partial(_rank, "timing-extra-family"))[:5])
        for family, ids in groups.items():
            count = 2 if family in extra_families else 1
            timing.extend(sorted(ids, key=partial(_rank, "timing-prompt"))[:count])
        selected_families = sorted(groups, key=partial(_rank, "utility-family"))
        for family in selected_families[:UTILITY_QUOTAS[stratum]]:
            utility.append(min(groups[family], key=partial(_rank, "utility-prompt")))

    return (sorted(timing, key=partial(_rank, "timing-order")),
            sorted(utility, key=partial(_rank, "utility-order")))


def _json_bytes(document):
    return (json.dumps(document, indent=2) + "\n").encode("utf-8")


def _publish(output, timing, utility):
    timing_data = _json_bytes({"schema_version": 1, "prompt_ids": timing})
    utility_data = _json_bytes({"schema_version": 1, "prompt_ids": utility})
    fingerprints = {
        "schema_version": 1,
        "selection_version": SELECTION_VERSION,
        "inputs_sha256": APPROVED_INPUT_SHA256,
        "timing_subset_sha256": sha256(timing_data).hexdigest(),
        "utility_subset_sha256": sha256(utility_data).hexdigest(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".h08-", dir=output.parent) as staging:
        directory = Path(staging) / "subsets"
        directory.mkdir(mode=0o700)
        (directory / "timing-subset.json").write_bytes(timing_data)
        (directory / "utility-subset.json").write_bytes(utility_data)
        (directory / "subset-fingerprints.json").write_bytes(_json_bytes(fingerprints))
        _require(not output.exists(), "H08 output directory already exists")
        directory.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Approved H05 test input JSONL.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New local output directory.")
    args = parser.parse_args(argv)
    try:
        _require(not args.output_dir.exists(), "H08 output directory already exists")
        raw = args.inputs.read_bytes()
        _require(sha256(raw).hexdigest() == APPROVED_INPUT_SHA256, "H08 approved H05 input fingerprint")
        rows = _read_input_rows(raw)
        timing, utility = select_subsets(rows.values())
        _publish(args.output_dir, timing, utility)
    except (ContractError, OSError, ValueError) as error:
        message = str(error) if isinstance(error, ContractError) else "H08 could not read or publish the subsets"
        print(message, file=sys.stderr)
        return 2

    print(f"H08 selected {len(timing)} timing and {len(utility)} utility prompts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
