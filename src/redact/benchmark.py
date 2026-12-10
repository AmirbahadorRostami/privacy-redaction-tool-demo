"""Local benchmark source ingestion and provenance."""
import argparse
import ast
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
import json
from os import fstat, link
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from .contracts import ContractError, _require, _utf8

NEMOTRON_REPOSITORY = "nvidia/Nemotron-PII"
NEMOTRON_REVISION = "b70ffaf5ff39e079776134c5bf4381f00a9fd1ed"
NEMOTRON_LICENSE = "CC-BY-4.0"
NEMOTRON_FILES = {
    "train": (
        "train-00000-of-00001.parquet",
        "9cb1a88c339ab84ddbc35ccdde4f6bb713300f5585881f9e02b8db1e0dfdbece",
    ),
    "test": (
        "test-00000-of-00001.parquet",
        "1a4b0512ecb5370f0992d29d0f9c07351e6de13f0d7ea33bb18cecb984780247",
    ),
}
_SOURCE_COLUMNS = ("uid", "text", "spans")
_CATEGORY_HINTS = {
    "first_name": "PERSON",
    "last_name": "PERSON",
    "email": "EMAIL",
    "phone_number": "PHONE",
    "street_address": "HOME_ADDRESS",
    "date_of_birth": "DOB",
}


@dataclass(frozen=True)
class Provenance:
    repository: str
    revision: str
    license: str
    source_url: str
    source_sha256: str
    upstream_split: str
    source_row_index: int
    source_row_count: int
    source_uid: str
    record_id: str
    source_group_id: str


@dataclass(frozen=True)
class SourceSpan:
    annotation_index: int
    label: str
    start: int
    end: int
    category_hint: str | None


@dataclass(frozen=True)
class ReviewFlag:
    code: str
    annotation_index: int | None = None


# Observations from the H03 audit for these exact pinned files.
_AUDIT_FLAGS = {
    ("test", 31990): ReviewFlag("AUDIT_INVALID_SURNAME", 8),
    ("train", 63621): ReviewFlag("AUDIT_DUPLICATE_TEXT"),
}


@dataclass(frozen=True)
class SourceDocument:
    provenance: Provenance
    text: str
    text_sha256: str
    source_spans: tuple[SourceSpan, ...]
    review_flags: tuple[ReviewFlag, ...]


def _open_parquet(stream):
    try:
        from pyarrow.parquet import ParquetFile
    except ModuleNotFoundError as exc:
        if exc.name != "pyarrow":
            raise
        raise ContractError("Install the dataset extra to read Parquet sources") from None
    return ParquetFile(stream)


def _file_stamp(stream):
    stat = fstat(stream.fileno())
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _source_rows(parquet, stream, stamp):
    for batch in parquet.iter_batches(columns=list(_SOURCE_COLUMNS)):
        rows = batch.to_pylist()
        _require(_file_stamp(stream) == stamp, "source file changed during import")
        yield from rows


def iter_nemotron(path: str | Path, split: str) -> Iterator[SourceDocument]:
    """Hash a local Parquet file and stream every original row in file order."""
    _require(type(split) is str and split in NEMOTRON_FILES, "upstream split")
    filename, digest = NEMOTRON_FILES[split]
    identity = f"{NEMOTRON_REPOSITORY}@{NEMOTRON_REVISION}"
    source_url = (
        f"https://huggingface.co/datasets/{NEMOTRON_REPOSITORY}"
        f"/resolve/{NEMOTRON_REVISION}/data/{filename}"
    )
    with Path(path).open("rb") as stream:
        stamp = _file_stamp(stream)
        _require(file_digest(stream, "sha256").hexdigest() == digest, "source SHA-256")
        _require(_file_stamp(stream) == stamp, "source file changed during import")
        stream.seek(0)
        with _open_parquet(stream) as parquet:
            _require(set(_SOURCE_COLUMNS) <= set(parquet.schema_arrow.names), "source schema")
            row_count = parquet.metadata.num_rows
            rows = _source_rows(parquet, stream, stamp)
            seen = 0
            for index, row in enumerate(rows):
                uid, text = row["uid"], row["text"]
                _require(type(uid) is str and bool(uid.strip()) and type(text) is str,
                         f"source row {index}")
                provenance = Provenance(
                    NEMOTRON_REPOSITORY, NEMOTRON_REVISION, NEMOTRON_LICENSE, source_url,
                    digest, split, index, row_count, uid, f"{identity}:{split}:{index}",
                    f"{identity}:uid:{uid}",
                )
                text_digest = sha256(_utf8(text, "source text")).hexdigest()
                spans, flags = parse_source_spans(text, row["spans"])
                if audit_flag := _AUDIT_FLAGS.get((split, index)):
                    flags += (audit_flag,)
                yield SourceDocument(provenance, text, text_digest, spans, flags)
                seen += 1
        _require(_file_stamp(stream) == stamp, "source file changed during import")
        _require(seen == row_count, "source row count")


def parse_source_spans(text: str, raw: object) -> tuple[tuple[SourceSpan, ...], tuple[ReviewFlag, ...]]:
    """Return exact source spans and separately flagged evidence."""
    if type(raw) is not str:
        return (), (ReviewFlag("INVALID_SPAN_PAYLOAD"),)
    try:
        annotations = ast.parse(raw.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return (), (ReviewFlag("INVALID_SPAN_PAYLOAD"),)
    if not isinstance(annotations, ast.List):
        return (), (ReviewFlag("INVALID_SPAN_PAYLOAD"),)

    spans = []
    flags = []
    for index, node in enumerate(annotations.elts):
        result = _source_span(text, node, index)
        if isinstance(result, ReviewFlag):
            flags.append(result)
        else:
            spans.append(result)
    return tuple(spans), tuple(flags)


def _source_span(text: str, node: ast.expr, index: int) -> SourceSpan | ReviewFlag:
    invalid = ReviewFlag("INVALID_ANNOTATION", index)
    if not isinstance(node, ast.Dict) or not all(
        isinstance(key, ast.Constant) and type(key.value) is str for key in node.keys
    ):
        return invalid
    fields = {key.value for key in node.keys}
    if len(fields) != len(node.keys):
        return invalid

    base = {"label", "text"}
    has_offsets = fields == base | {"start", "end"}
    has_occurrence = fields == base | {"occurrence"}
    if not (has_offsets or has_occurrence or fields == base):
        return invalid

    try:
        annotation = ast.literal_eval(node)
        label, reference = annotation["label"], annotation["text"]
        if type(reference) is int:
            reference = str(reference)
    except (TypeError, ValueError, RecursionError):
        return invalid
    if type(label) is not str or not label.strip() or type(reference) is not str or not reference:
        return invalid

    if has_offsets:
        start, end = annotation["start"], annotation["end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            return ReviewFlag("INVALID_BOUNDS", index)
        if text[start:end] != reference:
            return ReviewFlag("TEXT_MISMATCH", index)
    else:
        matches = [start for start in range(len(text)) if text.startswith(reference, start)]
        occurrence = annotation.get("occurrence", 1)
        if has_occurrence and (type(occurrence) is not int or occurrence < 1):
            return ReviewFlag("INVALID_OCCURRENCE", index)
        if not matches:
            return ReviewFlag("QUOTE_NOT_FOUND", index)
        if not has_occurrence and len(matches) > 1:
            return ReviewFlag("AMBIGUOUS_QUOTE", index)
        if occurrence > len(matches):
            return ReviewFlag("INVALID_OCCURRENCE", index)
        start = matches[occurrence - 1]
        end = start + len(reference)
    return SourceSpan(index, label, start, end, _CATEGORY_HINTS.get(label))


@dataclass(frozen=True)
class Transformation:
    instruction: str
    source_start: int
    source_end: int
    prompt_passage_start: int
    excluded_annotations: tuple[int, ...]


@dataclass(frozen=True)
class PromptDraft:
    provenance: Provenance
    source_text_sha256: str
    text: str
    source_spans: tuple[SourceSpan, ...]
    review_flags: tuple[ReviewFlag, ...]
    transformation: Transformation


def adapt_prompt(document: SourceDocument, instruction: str, *, start: int = 0,
                 end: int | None = None) -> PromptDraft:
    """Prefix a task instruction and translate contained spans to prompt offsets."""
    _utf8(instruction, "task instruction")
    _require(bool(instruction.strip()), "task instruction")
    if end is None:
        end = len(document.text)
    _require(type(start) is int and type(end) is int and 0 <= start < end <= len(document.text),
             "passage offsets")

    prefix = instruction + "\n\n"
    shift = len(prefix) - start
    adjusted = []
    flags = list(document.review_flags)
    excluded = []
    for span in document.source_spans:
        if start <= span.start and span.end <= end:
            adjusted.append(replace(span, start=span.start + shift, end=span.end + shift))
        else:
            excluded.append(span.annotation_index)
            if span.start < end and start < span.end:
                flags.append(ReviewFlag("CLIPPED_SOURCE_SPAN", span.annotation_index))
    transformation = Transformation(instruction, start, end, len(prefix), tuple(excluded))
    return PromptDraft(document.provenance, document.text_sha256, prefix + document.text[start:end],
                       tuple(adjusted), tuple(flags), transformation)


def write_nemotron_jsonl(path: str | Path, split: str, output: str | Path) -> dict:
    """Publish a local JSONL file only after reading and checking the whole source."""
    destination = Path(output)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Output already exists")

    rows = flagged_rows = spans = 0
    flag_counts = Counter()
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=destination.parent) as out:
        for document in iter_nemotron(path, split):
            row = {"schema_version": 1, **asdict(document)}
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            rows += 1
            spans += len(document.source_spans)
            flagged_rows += bool(document.review_flags)
            flag_counts.update(flag.code for flag in document.review_flags)
        out.flush()
        # Linking inside the destination directory publishes without a race or overwrite.
        link(out.name, destination)

    return {
        "upstream_split": split,
        "source_rows": rows,
        "verified_spans": spans,
        "rows_with_review_flags": flagged_rows,
        "review_flags": dict(flag_counts),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Import a pinned local Nemotron-PII Parquet file.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=NEMOTRON_FILES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        counts = write_nemotron_jsonl(args.source, args.split, args.output)
    except ContractError as exc:
        print(exc, file=sys.stderr)
        return 1
    except FileExistsError:
        print("Output already exists", file=sys.stderr)
        return 1
    except OSError:
        print("Unable to read source or write output", file=sys.stderr)
        return 1
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
