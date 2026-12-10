"""Optional local Laya boundary; importing this module never imports a model SDK."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import logging
import importlib
import importlib.metadata
import os
from pathlib import Path

from .contracts import _require
from .smoke_probe import verify_assets
from threading import RLock

_RUNTIME_LOCK = RLock()


class TokenOverflow(Exception):
    """The exact serialized request cannot fit without truncation."""


class RuntimeFailure(Exception):
    """Sanitized unavailable or incompatible local model runtime."""


@contextmanager
def quiet_runtime():
    """Serialize Python SDK calls and discard their console/log output in memory.

    The single-user application permits one active inference. Logging suppression
    is process-global for this scope; native/host traffic acceptance belongs to H09.
    Never expose third-party exception messages to interactive callers.
    """
    with _RUNTIME_LOCK:
        previous = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                yield
        finally:
            logging.disable(previous)


MODEL_REVISION = 'e333cb7c823cd1787276228260f56d02fbf5180b'
PACKAGE_VERSION = '0.4.31'
# Verified H04 English root, not the separate typed-decisions checkpoint.
PINNED_SHA256 = {
    'model.safetensors': '891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c',
    'rl_agent_config.json': 'ae287b56bbcf5f8c4f4541ae9dfd00c914c4c48b940b8398c3058af37ba92bbd',
    'config.json': '7add7c041b53f7091e65908553af79ab3f077946e5f2312d510ae13b17c7c134',
    'encoder/config.json': 'bf3ab80598fdccf414855a2ce80f22859e4492d06ca8a62ddd1cfb63972f8979',
    'tokenizer/tokenizer.json': '6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30',
    'tokenizer/tokenizer_config.json': '50044de60daaa73df97d262e15a40d4faf0160e7d742df64b377877a1320dd12',
    'README.md': '135828ba3ae068893a419f4498cff10a0b37097c85130142573069ba3ade7876',
}


class LocalLayaRuntime:
    """Lazy fixed-checkpoint boundary; reuse one instance for serial requests.

    File hashes are checked before/after initial load. Loaded objects stay in
    memory, not in an interactive disk cache. Changing pins requires a new
    configuration/source revision. Importing or constructing needs no SDK/assets.
    """

    def __init__(self, model_dir, assets_path, *, device='mps'):
        _require(type(device) is str and device in ('mps', 'cpu'), 'Laya device')
        _require(isinstance(model_dir, (str, Path)) and isinstance(assets_path, (str, Path)), 'local paths')
        self._model_dir = Path(model_dir)
        self._assets_path = Path(assets_path)
        self._device = device
        self._agent = None

    def _verify_assets(self):
        assets = verify_assets(self._assets_path, self._model_dir, 'laya')
        _require(len(assets) == len(PINNED_SHA256), 'English inventory')
        for asset in assets:
            name = asset['filename']
            _require(name in PINNED_SHA256 and asset['sha256'] == PINNED_SHA256[name]
                     and asset['revision'] == MODEL_REVISION
                     and asset['source'] == f'https://huggingface.co/convaiinnovations/laya/resolve/{MODEL_REVISION}/{name}'
                     and asset['license'] == 'Apache-2.0', 'English checkpoint pin')

    def _load(self):
        if self._agent is not None:
            return self._agent
        try:
            self._verify_assets()
            _require(importlib.metadata.version('laya') == PACKAGE_VERSION, 'Laya package pin')
            for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HUB_DISABLE_TELEMETRY'):
                os.environ[key] = '1'
            agent = importlib.import_module('laya').load(str(self._model_dir.resolve()),
                                                        device=self._device, backend='eager')
            _require(str(agent.device) == self._device, 'Laya device mismatch')
            self._verify_assets()
        except Exception:
            raise RuntimeFailure('Local Laya runtime unavailable') from None
        self._agent = agent
        return agent

    def check_budget(self, state, questions, *, max_len, head_max_len):
        """Check actual pinned SDK sequences without a model forward.

        Compare the configured sequence with an uncapped sequence from the same
        pinned tokenizer/builder. This catches head instructions/options lost to
        head_max_len as well as state truncation. SDK private encoding APIs are
        deliberately coupled to the exact package pin and real integration check.
        """
        with quiet_runtime():
            agent = self._load()
            try:
                _require(type(max_len) is int and max_len > 0 and type(head_max_len) is int
                         and head_max_len > 0, 'token limits')
                _require(type(questions) is dict and set(questions) == {'action'}, 'action question')
                internal = {'action': agent._to_internal(questions['action'])}
                actual = agent._encode_state(state, ['action'], internal,
                                              max_len=max_len, head_max_len=head_max_len)
                full = agent._encode_state(state, ['action'], internal,
                                            max_len=1_000_000, head_max_len=1_000_000)
                item = actual[0]
                if (item['ids'] != full[0]['ids'] or len(item['markers']) != 3
                        or item['options']['options'] != 3 or item['options']['options_distinct'] != 3
                        or item['state_stats']['truncated'] or item['state_stats']['state_tokens_dropped']):
                    raise TokenOverflow()
            except TokenOverflow:
                raise
            except ValueError:
                # The pinned SDK raises ValueError when option markers do not fit.
                raise TokenOverflow() from None
            except Exception:
                raise RuntimeFailure('Local Laya token preflight failed') from None

    def _execution_counter(self):
        """Check live device and the pinned SDK's per-forward CPU-retry counter."""
        agent = self._agent
        count = getattr(agent, 'cpu_fallback_count', None)
        if (str(agent.device) != self._device or type(count) is not int or count < 0):
            raise RuntimeFailure('Local Laya execution device unavailable')
        return count

    def predict(self, state, questions, *, max_len, head_max_len):
        with quiet_runtime():
            self.check_budget(state, questions, max_len=max_len, head_max_len=head_max_len)
            before = self._execution_counter()
            try:
                raw = self._agent.predict(state, questions, max_len=max_len, head_max_len=head_max_len)
            except Exception:
                raise RuntimeError('Laya inference failed') from None
            # The SDK can restore MPS after a successful CPU retry, so checking
            # device alone misses changed execution. Never accept that result.
            if self._execution_counter() != before:
                raise RuntimeFailure('Local Laya execution device changed')
            return raw
