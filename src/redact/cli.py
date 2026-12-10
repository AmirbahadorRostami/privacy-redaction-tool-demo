"""Launch the local app, preview smoke inputs, or run benchmark commands."""
import argparse
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys

from . import batch, report, utility_review
from .contracts import ContractError
from .pipeline import DETECTOR_IDS, analyze, make_config
from .policy import load_policy
from .smoke import load_inputs


def _runtime(args):
    if args.detector == "rules":
        return None
    if args.model is None or args.assets is None:
        raise ContractError("Model smoke requires --model and --assets")
    if args.detector == "laya-base":
        from .laya_runtime import LocalLayaRuntime

        return LocalLayaRuntime(args.model, args.assets, device=args.device or "mps")

    from .qwen_runtime import LocalQwenRuntime

    return LocalQwenRuntime(args.model, args.assets)


def _smoke(args):
    if args.device is not None and args.detector != "laya-base":
        raise ContractError("--device is available only for laya-base")

    prompts = load_inputs(args.inputs)
    prompt = next((p for p in prompts if p["prompt_id"] == args.prompt_id), None)
    if prompt is None:
        raise ContractError("Invalid smoke prompt ID")

    text = prompt["text"]
    revision = prompt["prompt_id"]
    policy = load_policy(args.policy)
    config = make_config(args.detector, policy)
    if args.device == "cpu":
        config = replace(config, config_id="laya-base-cpu")
    runtime = _runtime(args)
    try:
        detection, preview = analyze(text, policy, config, detector_id=args.detector,
                                     input_revision=revision, runtime=runtime)
    finally:
        if args.detector == "qwen":
            runtime.close()

    context = None
    if args.detector == "qwen":
        from .detectors.qwen import review_context

        context = review_context(text, detection, input_revision=revision, config=config)

    print(json.dumps({
        "prompt_id": revision,
        "detector": detection.detector_id,
        "config": asdict(config),
        "status": preview.status,
        "error_code": preview.error_code,
        "original_text": text,
        "proposed_text": preview.rendered_text if preview.status != "ERROR" else None,
        "findings": [asdict(finding) for finding in detection.findings],
        "unresolved_ids": preview.unresolved_ids,
        "review_context": context,
    }, ensure_ascii=False, indent=2))
    return int(preview.status == "ERROR")


def _ui():
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       HF_HUB_DISABLE_TELEMETRY="1")
    command = [
        sys.executable, "-m", "streamlit", "run",
        str(Path(__file__).with_name("streamlit_app.py").resolve()),
        "--server.address=127.0.0.1",
        "--browser.serverAddress=127.0.0.1",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
        "--server.enableStaticServing=false",
        "--server.enableCORS=true",
        "--server.enableXsrfProtection=true",
        "--server.fileWatcherType=none",
        "--client.showErrorDetails=none",
        "--client.showErrorLinks=false",
        "--client.toolbarMode=minimal",
    ]
    try:
        return subprocess.run(command, env=environment, check=False).returncode
    except KeyboardInterrupt:
        return 130


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ui", help="Launch the loopback-only Streamlit app.")
    smoke = commands.add_parser("smoke", help="Preview one fictional development prompt.")
    smoke.add_argument("--detector", choices=DETECTOR_IDS, required=True)
    smoke.add_argument("--prompt-id", required=True)
    smoke.add_argument("--inputs", type=Path, default=Path("data/smoke/inputs.json"))
    smoke.add_argument("--policy", type=Path, default=Path("config/privacy-policy-v1.0.json"))
    smoke.add_argument("--model", type=Path, help="Pinned local Laya directory or Qwen GGUF.")
    smoke.add_argument("--assets", type=Path, help="Local model inventory.")
    smoke.add_argument("--device", choices=("mps", "cpu"), help="Laya device (default: mps).")
    batch.add_commands(commands)
    report.add_command(commands)
    utility_review.add_commands(commands)
    args = parser.parse_args(argv)
    if args.command == "ui":
        return _ui()
    try:
        if args.command == "smoke":
            return _smoke(args)
        if args.command == "report":
            return report.run_command(args)
        if args.command in ("utility-packets", "utility-ratings"):
            return utility_review.run_command(args)
        return batch.run_command(args)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except ContractError as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
