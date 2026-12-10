import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from redact import benchmark
from redact.contracts import ContractError


class ParquetBatch(list):
    def to_pylist(self):
        return list(self)


class ParquetSource:
    schema_arrow = SimpleNamespace(names=["uid", "text", "spans", "text_tagged"])

    def __init__(self, *batches, row_count=None):
        self.batches = batches
        if row_count is None:
            row_count = sum(len(batch) for batch in batches)
        self.metadata = SimpleNamespace(num_rows=row_count)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def iter_batches(self, *, columns):
        assert columns == ["uid", "text", "spans"]
        return (ParquetBatch(batch) for batch in self.batches)


@pytest.fixture
def source_file(monkeypatch, tmp_path):
    content = b"fictional test for the Parquet boundary"
    path = tmp_path / "custom-input.parquet"
    path.write_bytes(content)
    digest = sha256(content).hexdigest()
    monkeypatch.setattr(
        benchmark, "NEMOTRON_FILES",
        {"train": ("train.parquet", digest), "test": ("test.parquet", digest)},
    )

    def configure(*batches, row_count=None):
        def open_parquet(stream):
            assert stream.tell() == 0
            assert stream.read() == content
            return ParquetSource(*batches, row_count=row_count)

        monkeypatch.setattr(benchmark, "_open_parquet", open_parquet)
        return path, digest

    return configure


def test_import_keeps_source_identity_and_group_across_batches(source_file):
    first = {"uid": "same", "text": "🧪 First row", "spans": "[]"}
    second = {"uid": "same", "text": "Second row", "spans": "[]"}
    path, digest = source_file([first], [second])

    docs = list(benchmark.iter_nemotron(path, "train"))

    assert [doc.text for doc in docs] == [first["text"], second["text"]]
    a, b = (doc.provenance for doc in docs)
    assert a.source_row_index == 0 and b.source_row_index == 1
    assert a.source_row_count == b.source_row_count == 2
    assert a.record_id != b.record_id
    assert a.source_group_id == b.source_group_id
    assert a.source_uid == b.source_uid == "same"
    assert a.repository == "nvidia/Nemotron-PII"
    assert a.revision == benchmark.NEMOTRON_REVISION
    assert a.license == "CC-BY-4.0"
    assert a.source_sha256 == b.source_sha256 == digest
    assert a.upstream_split == "train"
    assert a.source_url.endswith(f"/resolve/{a.revision}/data/train.parquet")
    assert docs[0].text_sha256 == sha256(first["text"].encode()).hexdigest()

    upstream_test = list(benchmark.iter_nemotron(path, "test"))[0]
    assert upstream_test.provenance.record_id != a.record_id
    assert upstream_test.provenance.source_group_id == a.source_group_id


def test_rejects_wrong_bytes_before_parquet_parse(source_file):
    path, _ = source_file()
    path.write_bytes(b"wrong bytes")
    with pytest.raises(ContractError, match="source SHA-256"):
        list(benchmark.iter_nemotron(path, "train"))


def test_rejects_unknown_split(source_file):
    path, _ = source_file()
    with pytest.raises(ContractError, match="upstream split"):
        list(benchmark.iter_nemotron(path, "dev"))


def test_checks_row_count_and_reports_bad_rows_without_content(source_file):
    path, _ = source_file([{"uid": "fake", "text": "ok", "spans": "[]"}], row_count=2)
    with pytest.raises(ContractError, match="source row count"):
        list(benchmark.iter_nemotron(path, "train"))

    path, _ = source_file([{"uid": "", "text": "SECRET SENTINEL", "spans": "[]"}])
    with pytest.raises(ContractError, match="source row 0") as exc:
        list(benchmark.iter_nemotron(path, "train"))
    assert "SECRET SENTINEL" not in str(exc.value)


def test_parses_real_shape_and_keeps_explicit_repeated_span():
    text = "🧪 Ada met Ada at 9"
    raw = """[
        {'label': 'first_name', 'text': 'Ada', 'start': 10, 'end': 13},
        {'label': 'age', 'text': 9, 'start': 17, 'end': 18}
    ]"""
    spans, flags = benchmark.parse_source_spans(text, raw)
    assert flags == ()
    assert [(s.annotation_index, s.label, s.start, s.end, s.category_hint) for s in spans] == [
        (0, "first_name", 10, 13, "PERSON"),
        (1, "age", 17, 18, None),
    ]


def test_exact_bounds_never_repair_a_case_mismatch_using_another_occurrence():
    raw = """[
        {'label': 'last_name', 'text': 'Vale', 'start': 0, 'end': 4},
        {'label': 'last_name', 'text': 'Vale', 'start': 5, 'end': 9},
        {'label': 'last_name', 'text': 'Vale', 'start': True, 'end': 9},
        {'label': 'last_name', 'text': 'Vale', 'start': 5, 'end': 12}
    ]"""
    spans, flags = benchmark.parse_source_spans("vale Vale", raw)
    assert [(span.start, span.end) for span in spans] == [(5, 9)]
    assert [(flag.annotation_index, flag.code) for flag in flags] == [
        (0, "TEXT_MISMATCH"), (2, "INVALID_BOUNDS"), (3, "INVALID_BOUNDS"),
    ]


def test_quote_only_requires_a_unique_or_explicit_occurrence():
    raw = """[
        {'label': 'first_name', 'text': 'aa', 'occurrence': 2},
        {'label': 'first_name', 'text': 'aa'},
        {'label': 'first_name', 'text': 'zz'},
        {'label': 'first_name', 'text': 'aa', 'occurrence': 4},
        {'label': 'first_name', 'text': 'aa', 'occurrence': True},
        {'label': 'first_name', 'text': 'end'}
    ]"""
    spans, flags = benchmark.parse_source_spans("🧪 aaaa end", raw)
    assert [(s.start, s.end) for s in spans] == [(3, 5), (7, 10)]
    assert [(f.annotation_index, f.code) for f in flags] == [
        (1, "AMBIGUOUS_QUOTE"), (2, "QUOTE_NOT_FOUND"),
        (3, "INVALID_OCCURRENCE"), (4, "INVALID_OCCURRENCE"),
    ]


@pytest.mark.parametrize("payload", [None, "", "{'spans': []}", "[[", "SECRET SENTINEL"])
def test_malformed_payload_has_a_sanitized_review_flag(payload):
    spans, flags = benchmark.parse_source_spans("fictional text", payload)
    assert not spans
    assert [(f.annotation_index, f.code) for f in flags] == [(None, "INVALID_SPAN_PAYLOAD")]


def test_invalid_entries_and_expressions_are_individually_flagged(tmp_path):
    sentinel = tmp_path / "unexpected"
    raw = f"""[
        {{'label': 'first_name', 'text': 'Ada', 'start': 0}},
        {{'label': 'first_name', 'text': open({str(sentinel)!r}, 'w')}},
        {{'label': 'first_name', 'text': 'a', 'text': 'Ada'}},
        {{'label': 'first_name', 'text': 'Ada'}}
    ]"""
    spans, flags = benchmark.parse_source_spans("Ada", raw)
    assert [(s.annotation_index, s.start, s.end) for s in spans] == [(3, 0, 3)]
    assert [(f.annotation_index, f.code) for f in flags] == [
        (0, "INVALID_ANNOTATION"), (1, "INVALID_ANNOTATION"), (2, "INVALID_ANNOTATION"),
    ]
    assert not sentinel.exists()


def test_import_stores_spans_and_flags_separately(source_file):
    path, _ = source_file([{"uid": "fake", "text": "Ada at noon", "spans": """[
        {'label': 'first_name', 'text': 'Ada', 'start': 0, 'end': 3},
        {'label': 'date_of_birth', 'text': 'night', 'start': 7, 'end': 11}
    ]"""}])
    doc = next(benchmark.iter_nemotron(path, "train"))
    assert [s.category_hint for s in doc.source_spans] == ["PERSON"]
    assert [f.code for f in doc.review_flags] == ["TEXT_MISMATCH"]


def test_adapt_prompt_recalculates_repeated_unicode_spans(source_file):
    source = "🧪 Ada met Ada"
    path, _ = source_file([{"uid": "fake", "text": source, "spans": """[
        {'label': 'first_name', 'text': 'Ada', 'start': 2, 'end': 5},
        {'label': 'first_name', 'text': 'Ada', 'start': 10, 'end': 13}
    ]"""}])
    doc = next(benchmark.iter_nemotron(path, "train"))
    instruction = "Summarize for Ada\u0301 🧪"

    prompt = benchmark.adapt_prompt(doc, instruction)

    prefix = instruction + "\n\n"
    assert prompt.text == prefix + source
    assert prompt.provenance == doc.provenance
    assert prompt.source_text_sha256 == doc.text_sha256
    assert prompt.transformation.instruction == instruction
    assert (prompt.transformation.source_start, prompt.transformation.source_end) == (0, len(source))
    assert prompt.transformation.prompt_passage_start == len(prefix)
    assert prompt.transformation.excluded_annotations == ()
    assert [(span.start, span.end) for span in prompt.source_spans] == [
        (len(prefix) + 2, len(prefix) + 5),
        (len(prefix) + 10, len(prefix) + 13),
    ]
    assert all(prompt.text[s.start:s.end] == "Ada" for s in prompt.source_spans)


def test_adapt_prompt_tracks_excluded_and_clipped_spans(source_file):
    path, _ = source_file([{"uid": "fake", "text": "Ada met Niko at 9", "spans": """[
        {'label': 'first_name', 'text': 'Ada', 'start': 0, 'end': 3},
        {'label': 'first_name', 'text': 'Niko', 'start': 8, 'end': 12},
        {'label': 'age', 'text': 9, 'start': 16, 'end': 17},
        {'label': 'first_name', 'text': 'Rae', 'start': 0, 'end': 3}
    ]"""}])
    doc = next(benchmark.iter_nemotron(path, "train"))

    prompt = benchmark.adapt_prompt(doc, "Summarize", start=1, end=14)

    assert prompt.text == "Summarize\n\nda met Niko a"
    assert prompt.transformation.excluded_annotations == (0, 2)
    assert (prompt.transformation.source_start, prompt.transformation.source_end) == (1, 14)
    assert [(s.annotation_index, prompt.text[s.start:s.end]) for s in prompt.source_spans] == [
        (1, "Niko"),
    ]
    assert [(f.code, f.annotation_index) for f in prompt.review_flags] == [
        ("TEXT_MISMATCH", 3), ("CLIPPED_SOURCE_SPAN", 0),
    ]


@pytest.mark.parametrize("start,end", [(True, 3), (0, False), (-1, 2), (2, 2), (0, 4)])
def test_adapt_prompt_rejects_invalid_window(source_file, start, end):
    path, _ = source_file([{"uid": "fake", "text": "Ada", "spans": "[]"}])
    doc = next(benchmark.iter_nemotron(path, "train"))
    with pytest.raises(ContractError, match="passage offsets"):
        benchmark.adapt_prompt(doc, "Summarize", start=start, end=end)


@pytest.mark.parametrize("instruction", [" ", "", None, "\ud800"])
def test_adapt_prompt_rejects_invalid_instruction(source_file, instruction):
    path, _ = source_file([{"uid": "fake", "text": "Ada", "spans": "[]"}])
    doc = next(benchmark.iter_nemotron(path, "train"))
    with pytest.raises(ContractError, match="task instruction"):
        benchmark.adapt_prompt(doc, instruction)


def test_jsonl_export_preserves_evidence_and_reports_only_counts(source_file, tmp_path, capsys):
    path, digest = source_file([{"uid": "fake", "text": "🧪 Ada SECRET SENTINEL", "spans": """[
        {'label': 'first_name', 'text': 'Ada', 'start': 2, 'end': 5},
        {'label': 'email', 'text': 'case@example.test'}
    ]"""}])
    output = tmp_path / "local.jsonl"

    assert benchmark.main(["--source", str(path), "--split", "train", "--output", str(output)]) == 0

    record = json.loads(output.read_text("utf-8"))
    assert record["schema_version"] == 1
    assert record["text"][2:5] == "Ada"
    assert record["provenance"]["source_sha256"] == digest
    assert record["source_spans"][0]["category_hint"] == "PERSON"
    assert record["review_flags"] == [{"code": "QUOTE_NOT_FOUND", "annotation_index": 1}]
    assert "action" not in record["source_spans"][0]
    result = capsys.readouterr()
    assert not result.err
    assert "SECRET SENTINEL" not in result.out
    assert json.loads(result.out) == {
        "upstream_split": "train",
        "source_rows": 1,
        "verified_spans": 1,
        "rows_with_review_flags": 1,
        "review_flags": {"QUOTE_NOT_FOUND": 1},
    }


def test_jsonl_export_leaves_no_partial_file_on_error(source_file, tmp_path):
    path, _ = source_file([{"uid": "fake", "text": "ok", "spans": "[]"}], row_count=2)
    output = tmp_path / "local.jsonl"
    with pytest.raises(ContractError, match="source row count"):
        benchmark.write_nemotron_jsonl(path, "train", output)
    assert sorted(tmp_path.iterdir()) == [path]


def test_jsonl_export_does_not_overwrite_an_existing_file(source_file, tmp_path, capsys):
    path, _ = source_file()
    output = tmp_path / "local.jsonl"
    output.write_text("earlier import", encoding="utf-8")

    assert benchmark.main(["--source", str(path), "--split", "train", "--output", str(output)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert output.read_text("utf-8") == "earlier import"
    assert sorted(tmp_path.iterdir()) == sorted([path, output])


def test_jsonl_export_handles_a_competing_writer(source_file, tmp_path, monkeypatch):
    path, _ = source_file()
    output = tmp_path / "local.jsonl"

    def competing_import(*args):
        output.write_text("other process", encoding="utf-8")
        return iter(())

    monkeypatch.setattr(benchmark, "iter_nemotron", competing_import)
    with pytest.raises(FileExistsError):
        benchmark.write_nemotron_jsonl(path, "train", output)
    assert output.read_text("utf-8") == "other process"
    assert sorted(tmp_path.iterdir()) == sorted([path, output])


def test_malformed_nested_literal_does_not_abort_the_row():
    spans, flags = benchmark.parse_source_spans(
        "Ada", "[{'label': 'first_name', 'text': {[]: 'Ada'}}, "
        "{'label': 'first_name', 'text': 'Ada'}]",
    )
    assert [(s.annotation_index, s.start, s.end) for s in spans] == [(1, 0, 3)]
    assert [(f.annotation_index, f.code) for f in flags] == [(0, "INVALID_ANNOTATION")]


@pytest.mark.parametrize("change", ["open", "next batch", "end of file"])
def test_source_rewrite_never_publishes_stale_provenance(source_file, monkeypatch, tmp_path, change):
    row = {"uid": "fictional", "text": "Original", "spans": "[]"}
    path, _ = source_file([row], [row])

    def rewrite():
        path.write_bytes(b"x" * path.stat().st_size)

    class ChangingSource(ParquetSource):
        def iter_batches(self, *, columns):
            first, second = super().iter_batches(columns=columns)
            yield first
            if change == "next batch":
                rewrite()
            yield second
            if change == "end of file":
                rewrite()

    def open_parquet(stream):
        if change == "open":
            rewrite()
        return ChangingSource([row], [row])

    monkeypatch.setattr(benchmark, "_open_parquet", open_parquet)
    output = tmp_path / "local.jsonl"
    with pytest.raises(ContractError, match="source file changed"):
        benchmark.write_nemotron_jsonl(path, "train", output)
    assert sorted(tmp_path.iterdir()) == [path]


def test_iterator_checks_materialized_batch_before_yielding(source_file, monkeypatch):
    row = {"uid": "fictional", "text": "Original", "spans": "[]"}
    path, _ = source_file([row])

    class ChangingBatch(ParquetBatch):
        def to_pylist(self):
            path.write_bytes(b"x" * path.stat().st_size)
            return super().to_pylist()

    class ChangingSource(ParquetSource):
        def iter_batches(self, *, columns):
            yield ChangingBatch([row])

    monkeypatch.setattr(benchmark, "_open_parquet", lambda stream: ChangingSource([row]))
    with pytest.raises(ContractError, match="source file changed"):
        next(benchmark.iter_nemotron(path, "train"))
