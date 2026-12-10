"""Verify the local Qwen boundary with a controlled llama-cpp-python SDK."""
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from redact import qwen_runtime as runtime_module
from redact.laya_runtime import RuntimeFailure, TokenOverflow
from redact.qwen_runtime import LocalQwenRuntime
from redact.smoke import QWEN_SCHEMA

MODEL_BYTES = b"fictional model file"
MODEL_NAME = "Qwen3-4B-Q4_K_M.gguf"
TEMPLATE = "fictional chat template"
RENDERED = b"full templated context and assistant prefix"
MESSAGES = [{"role": "user", "content": '{"text": "Fictional input"}'}]


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    model_path = tmp_path / MODEL_NAME
    model_path.write_bytes(MODEL_BYTES)
    assets_path = tmp_path / "assets.json"
    asset = {
        "asset_id": "qwen:fictional",
        "kind": "model",
        "source": "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/"
                  + runtime_module.MODEL_REVISION + "/" + MODEL_NAME,
        "revision": runtime_module.MODEL_REVISION,
        "filename": MODEL_NAME,
        "license": "Apache-2.0",
        "sha256": sha256(MODEL_BYTES).hexdigest(),
    }
    inventory = {"schema_version": "1", "assets": [asset]}
    assets_path.write_text(json.dumps(inventory))
    monkeypatch.setattr(runtime_module, "MODEL_SHA256", asset["sha256"])
    monkeypatch.setattr(runtime_module, "TEMPLATE_SHA256", sha256(TEMPLATE.encode()).hexdigest())

    events = []
    params = SimpleNamespace(version="0.3.36", offload=True, template=TEMPLATE,
                             n_ctx=4096, prompt_count=2200, change_asset=False,
                             inference_error=False, grammar_error=False)

    class Model:
        def __init__(self, **kwargs):
            events.append(("load", kwargs))
            if params.change_asset:
                model_path.write_bytes(b"unexpected mutation")
            self.metadata = {"tokenizer.chat_template": params.template}
            self._model = SimpleNamespace(token_get_text=lambda token: {1: "<eos>", 2: "<bos>"}[token])

        def n_ctx(self):
            return params.n_ctx

        def token_eos(self):
            return 1

        def token_bos(self):
            return 2

        def tokenize(self, value, **kwargs):
            events.append(("tokenize", value, kwargs))
            return [4] * params.prompt_count

        def close(self):
            events.append(("close",))

    class Formatter:
        def __init__(self, **kwargs):
            events.append(("formatter", kwargs))

        def __call__(self, *, messages, **kwargs):
            events.append(("format", messages, kwargs))
            return SimpleNamespace(prompt=RENDERED.decode(), added_special=True)

    def to_handler(formatter):
        def handle(*, llama, messages, **kwargs):
            formatter(messages=messages)
            events.append(("forward", kwargs))
            if params.inference_error:
                raise ValueError("sensitive runtime detail")
            return {"choices": []}

        return handle

    def compile_grammar(schema, *, verbose):
        events.append(("grammar", json.loads(schema), verbose))
        if params.grammar_error:
            raise RuntimeError("sensitive grammar detail")
        return "strict-schema-grammar"

    sdk = SimpleNamespace(
        Llama=Model,
        llama_supports_gpu_offload=lambda: params.offload,
        LlamaGrammar=SimpleNamespace(from_json_schema=compile_grammar),
        llama_chat_format=SimpleNamespace(Jinja2ChatFormatter=Formatter,
                                          chat_formatter_to_chat_completion_handler=to_handler),
    )

    def import_sdk(name):
        events.append(("import", name))
        assert name == "llama_cpp"
        return sdk

    def package_version(name):
        events.append(("version", name))
        assert name == "llama-cpp-python"
        return params.version

    monkeypatch.setattr(runtime_module.importlib, "import_module", import_sdk)
    monkeypatch.setattr(runtime_module.importlib.metadata, "version", package_version)
    return SimpleNamespace(runtime=LocalQwenRuntime(model_path, assets_path), events=events,
                           model_path=model_path, assets_path=assets_path, inventory=inventory,
                           params=params)


def names(boundary):
    return [event[0] for event in boundary.events]


def test_load_is_lazy_and_reuses_the_pinned_gguf_with_strict_schema(boundary):
    assert boundary.events == []
    assert boundary.runtime.predict(MESSAGES) == {"choices": []}
    assert boundary.runtime.predict(MESSAGES) == {"choices": []}
    assert names(boundary).count("load") == names(boundary).count("grammar") == 1
    assert ("load", {"model_path": str(boundary.model_path), "n_ctx": 4096,
                     "n_gpu_layers": -1, "seed": 0, "verbose": False}) in boundary.events
    assert ("grammar", QWEN_SCHEMA, False) in boundary.events
    assert ("formatter", {"template": TEMPLATE, "eos_token": "<eos>", "bos_token": "<bos>",
                          "stop_token_ids": [1]}) in boundary.events
    assert ("format", MESSAGES, {}) in boundary.events
    assert ("tokenize", RENDERED, {"add_bos": False, "special": True}) in boundary.events
    assert ("forward", {"temperature": 0, "max_tokens": 512, "stream": False,
                        "grammar": "strict-schema-grammar"}) in boundary.events


def test_exact_token_budget_is_checked_before_generation_and_allows_equality(boundary):
    boundary.params.prompt_count = 3585
    with pytest.raises(TokenOverflow):
        boundary.runtime.predict(MESSAGES)
    assert "forward" not in names(boundary)
    boundary.params.prompt_count = 3584
    assert boundary.runtime.predict(MESSAGES) == {"choices": []}
    assert names(boundary).count("load") == names(boundary).count("forward") == 1


@pytest.mark.parametrize("field,value", [
    ("revision", "0" * 40), ("source", "https://example.org/model"),
    ("license", "unknown"), ("sha256", "0" * 64),
])
def test_asset_pin_mismatch_stops_before_sdk_import(boundary, field, value):
    boundary.inventory["assets"][0][field] = value
    boundary.assets_path.write_text(json.dumps(boundary.inventory))
    with pytest.raises(RuntimeFailure, match="Local Qwen runtime unavailable"):
        boundary.runtime.predict(MESSAGES)
    assert "import" not in names(boundary)


@pytest.mark.parametrize("field,value,loaded", [
    ("version", "0.3.35", False), ("offload", False, False),
    ("template", "wrong template", True), ("n_ctx", 2048, True),
    ("change_asset", True, True), ("grammar_error", True, True),
])
def test_incompatible_sdk_or_pinned_runtime_never_generates(boundary, field, value, loaded):
    setattr(boundary.params, field, value)
    with pytest.raises(RuntimeFailure, match="Local Qwen runtime unavailable"):
        boundary.runtime.predict(MESSAGES)
    assert ("load" in names(boundary)) == loaded
    assert ("close" in names(boundary)) == loaded
    assert "forward" not in names(boundary)


def test_inference_error_is_sanitized_and_explicit_close_releases_model(boundary):
    boundary.params.inference_error = True
    with pytest.raises(RuntimeError, match="^Local Qwen inference failed$"):
        boundary.runtime.predict(MESSAGES)
    boundary.runtime.close()
    boundary.runtime.close()
    assert names(boundary).count("close") == 1
