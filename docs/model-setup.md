# Set up Base Laya and Qwen3-4B

The model workflow uses Apple silicon macOS and ARM64 Python 3.11.15. Base Laya uses PyTorch MPS, and Qwen3-4B uses llama.cpp with Metal. Allow several GB of free disk space for the two models and dependencies. The models alone occupy about 3.1 GiB. Use an internet connection for installation and downloads.

## Install the runtimes

Run from the cloned repository root. Confirm that `uname -m` prints `arm64` and that Apple Command Line Tools are available. If `xcode-select -p` fails, run `xcode-select --install` and complete the installation before proceeding.

```sh
uv python install 3.11.15
CMAKE_ARGS="-DGGML_METAL=on" uv sync --locked --extra ui --extra laya --extra qwen
uv run --locked --offline --no-sync python -c "import platform, sys; print(platform.machine()); print(sys.version)"
```

The command should report `arm64` and Python `3.11.15`. Include all three extras in later syncs to keep the UI and both runtimes installed.

## Download and verify the model files

Run the following in order from the repository root. The `hf` executable is installed with the Laya extra. The Laya download uses a staging directory because Hugging Face stores download metadata there. Keep the upstream model cards and Qwen license notice with the downloads. The two models are distributed under Apache-2.0 by their publishers. [Laya model card](https://huggingface.co/convaiinnovations/laya) · [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-GGUF)

```sh
.venv/bin/hf download convaiinnovations/laya \
  model.safetensors rl_agent_config.json config.json \
  encoder/config.json tokenizer/tokenizer.json tokenizer/tokenizer_config.json README.md \
  --revision e333cb7c823cd1787276228260f56d02fbf5180b \
  --local-dir model-assets/downloads/laya

.venv/bin/hf download Qwen/Qwen3-4B-GGUF \
  Qwen3-4B-Q4_K_M.gguf LICENSE README.md \
  --revision bc640142c66e1fdd12af0bd68f40445458f3869b \
  --local-dir model-assets/qwen
```

Run this Python block once to hash the downloaded bytes against the runtime pins, copy the seven Laya files into the runtime directory, and write the inventories the app expects. The block can be rerun to repair an incomplete setup.

```sh
uv run --locked --offline --no-sync python - <<'PY'
import hashlib
import json
import shutil
from pathlib import Path

from redact import laya_runtime, qwen_runtime

setups = (
    (
        "laya", "convaiinnovations/laya", laya_runtime.MODEL_REVISION,
        Path("model-assets/downloads/laya"), Path("model-assets/laya-english"),
        laya_runtime.PINNED_SHA256,
    ),
    (
        "qwen", "Qwen/Qwen3-4B-GGUF", qwen_runtime.MODEL_REVISION,
        Path("model-assets/qwen"), Path("model-assets/qwen"),
        {qwen_runtime.MODEL_FILENAME: qwen_runtime.MODEL_SHA256},
    ),
)
for detector, repo, revision, download_dir, runtime_dir, pins in setups:
    assets = []
    for name, expected in pins.items():
        source = download_dir / name
        with source.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise SystemExit(f"Checksum mismatch for {source}. Download the pinned file again.")
        if download_dir != runtime_dir:
            target = runtime_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        assets.append({
            "asset_id": f"{detector}:{name}",
            "kind": "model",
            "source": f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
            "revision": revision,
            "filename": name,
            "license": "Apache-2.0",
            "sha256": digest,
        })
    inventory = Path(f"config/local.{detector}-assets.json")
    inventory.write_text(
        json.dumps({"schema_version": "1", "assets": assets}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"{detector}: verified {len(assets)} files and wrote {inventory}")
PY
```

## Launch and run both models

```sh
uv run --locked --offline --no-sync python -m redact.cli ui
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) and follow the [demo steps](../README.md#compare-the-detectors). Select **Base Laya** or **Qwen3-4B** and click **Analyze** after each switch. Give the first analysis time to load the model. The app shows an error and withholds download if a runtime or result fails validation.

If a model reports a local runtime error, check the architecture, the model downloads and inventories, and that the locked model extras are still installed. For Qwen, make sure the runtime was installed with Metal enabled. You can switch to **Rules** while troubleshooting.
