# Privacy Redaction Tool

Preview and redact personal information in short English prompts before sharing them. The local app covers names, personal email addresses and phone numbers, home addresses, and dates of birth. It lets you correct findings and download a redacted text file.

The app offers three detectors. **Rules** uses deterministic patterns and context rules. **Base Laya** classifies candidates from the same scanner. **Qwen3-4B** finds passages independently. All three use the same [redaction policy](docs/privacy-policy.md), preview, and export controls.

## Quick start

Install [Git](https://git-scm.com/install/) and [uv](https://docs.astral.sh/uv/getting-started/installation/). The demo targets Apple silicon macOS with ARM64 Python 3.11.15. The three-detector setup was tested on an Apple M2 Max with 32 GB of unified memory. Other machines can try the Rules path if the locked UI dependencies install for their platform.

Clone the public repo and run these commands from its root. The Rules setup uses an internet connection to install dependencies and requires no model downloads.

```sh
git clone https://github.com/AmirbahadorRostami/privacy-redaction-tool-demo.git
cd privacy-redaction-tool-demo
uv python install 3.11.15
uv sync --locked --extra ui
uv run --locked --offline --no-sync python -m redact.cli ui
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Keep the terminal running while you use the app. Press **Ctrl+C** there to stop it. To enable the other detectors, follow the [local model setup](docs/model-setup.md) and then restart the app with the same launch command.

If the port is in use, prefix the launch command with `STREAMLIT_SERVER_PORT=8502` and open [http://127.0.0.1:8502](http://127.0.0.1:8502).

## Try the demo

### Compare the detectors

Paste this fictional prompt into **Original prompt**.

> Draft a greeting to my tenant Maya Chen.

Run **Rules** and select **Analyze**. With the models installed, repeat with **Base Laya** and **Qwen3-4B** on the same prompt. Switching detectors clears the previous preview. Compare how each handles the name and how much of the greeting request it preserves.

### Review and download

For this exercise, select **Rules** and paste this separate fictional prompt.

> My birthday is May 12. The application deadline is May 12. Contact maya@example.com to discuss the plan. Summarize the deadline.

1. Select **Rules** and click **Analyze**. The birthday becomes `[DOB_1]` and the application deadline remains visible. The email needs a decision, so the download is unavailable.
2. Click **Redact finding** for the email. Select **Download redacted text** and open the UTF-8 file. Check that it contains `[DOB_1]`, `[EMAIL_1]`, and the deadline.
3. Edit the prompt or switch detectors. The previous preview and download disappear. Select **Analyze** again to get a current preview.
4. To mask missed text, enter its exact quote, its occurrence number counting from 1, and its category, then select **Add redaction**. Use **Keep finding** to preserve a passage. Select **Clear** to reset the session.

After setup, the app runs locally. It listens only on the loopback address, keeps interactive text in session memory, and disables usage reporting and automatic model fetching. Review each preview before sharing it. The tool can miss identifiers and only covers the five categories above.

## Run the tests

From the repo root, install the locked UI and dataset extras and run pytest. The tests use fictional fixtures. Combine these extras with any model extras you want to keep in the same environment.

```sh
uv sync --locked --extra ui --extra dataset
uv run --locked --offline --no-sync pytest
```

The repository includes application and evaluation code, the policy, and fictional development fixtures. Set up the model weights separately through their upstream repositories. The full study benchmark and scored runs are outside this demo.
