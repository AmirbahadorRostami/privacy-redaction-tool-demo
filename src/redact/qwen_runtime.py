"""Lazy local llama-cpp-python boundary for the pinned Qwen GGUF."""
from hashlib import sha256
import importlib
import importlib.metadata
import json
from pathlib import Path

from .contracts import _require
from .laya_runtime import RuntimeFailure, TokenOverflow, quiet_runtime
from .smoke import QWEN_SCHEMA
from .smoke_probe import verify_assets

PACKAGE_VERSION = "0.3.36"
MODEL_REVISION = "bc640142c66e1fdd12af0bd68f40445458f3869b"
MODEL_SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
TEMPLATE_SHA256 = "57f1fd00f0013a2be96aa79b857391f27e23df5b5f847072b524c897e24d0361"
MODEL_FILENAME = "Qwen3-4B-Q4_K_M.gguf"
MODEL_SOURCE = f"https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/{MODEL_REVISION}/{MODEL_FILENAME}"
CONTEXT_TOKENS = 4096
OUTPUT_TOKENS = 512


class LocalQwenRuntime:
    """Load checked local assets once and serve serial requests in memory."""

    def __init__(self, model_path, assets_path):
        _require(isinstance(model_path, (str, Path)) and isinstance(assets_path, (str, Path)),
                 "local paths")
        self._model_path = Path(model_path)
        self._assets_path = Path(assets_path)
        self._loaded = None

    def _verify_assets(self):
        [asset] = verify_assets(self._assets_path, self._model_path, "qwen")
        _require(asset["filename"] == MODEL_FILENAME and asset["source"] == MODEL_SOURCE
                 and asset["revision"] == MODEL_REVISION and asset["sha256"] == MODEL_SHA256
                 and asset["license"] == "Apache-2.0", "Qwen checkpoint pin")

    def _load(self):
        if self._loaded is not None:
            return self._loaded
        model = None
        try:
            self._verify_assets()
            _require(importlib.metadata.version("llama-cpp-python") == PACKAGE_VERSION,
                     "Qwen package pin")
            sdk = importlib.import_module("llama_cpp")
            _require(sdk.llama_supports_gpu_offload(), "Qwen GPU offload")
            model = sdk.Llama(model_path=str(self._model_path.resolve()), n_ctx=CONTEXT_TOKENS,
                              n_gpu_layers=-1, seed=0, verbose=False)
            template = model.metadata["tokenizer.chat_template"]
            _require(sha256(template.encode("utf-8")).hexdigest() == TEMPLATE_SHA256,
                     "Qwen chat template pin")
            _require(model.n_ctx() == CONTEXT_TOKENS, "Qwen context size")
            eos, bos = model.token_eos(), model.token_bos()
            formatter = sdk.llama_chat_format.Jinja2ChatFormatter(
                template=template,
                eos_token=model._model.token_get_text(eos) if eos != -1 else "",
                bos_token=model._model.token_get_text(bos) if bos != -1 else "",
                stop_token_ids=[eos],
            )
            grammar = sdk.LlamaGrammar.from_json_schema(json.dumps(QWEN_SCHEMA), verbose=False)
            self._verify_assets()
        except Exception:
            if model is not None:
                try:
                    model.close()
                except Exception:
                    pass
            raise RuntimeFailure("Local Qwen runtime unavailable") from None

        def format_with_budget(**kwargs):
            # Match the pinned SDK handler's tokenization, including the chat prefix.
            formatted = formatter(**kwargs)
            tokens = model.tokenize(formatted.prompt.encode("utf-8"),
                                    add_bos=not formatted.added_special, special=True)
            if len(tokens) + OUTPUT_TOKENS > CONTEXT_TOKENS:
                raise TokenOverflow()
            return formatted

        handler = sdk.llama_chat_format.chat_formatter_to_chat_completion_handler(format_with_budget)
        self._loaded = (model, handler, grammar)
        return self._loaded

    def predict(self, messages):
        with quiet_runtime():
            model, handler, grammar = self._load()
            try:
                return handler(llama=model, messages=messages, temperature=0, stream=False,
                               max_tokens=OUTPUT_TOKENS, grammar=grammar)
            except TokenOverflow:
                raise
            except Exception:
                raise RuntimeError("Local Qwen inference failed") from None

    def close(self):
        """Release model and context memory. A later request reloads the pins."""
        with quiet_runtime():
            if self._loaded is not None:
                model, _, _ = self._loaded
                self._loaded = None
                model.close()
