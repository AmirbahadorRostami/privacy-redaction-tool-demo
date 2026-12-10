"""Check the supported launch path and the interactive data boundary."""
import logging
import os
from pathlib import Path
import sys
from subprocess import CompletedProcess

import pytest

from redact import cli, pipeline

SENTINEL = Path("data/smoke/privacy-sentinel.txt")


def test_ui_launcher_enforces_local_settings(monkeypatch):
    monkeypatch.setenv("STREAMLIT_SERVER_ADDRESS", "0.0.0.0")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "true")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    def run(command, *, env, check):
        assert command[:4] == [sys.executable, "-m", "streamlit", "run"]
        assert Path(command[4]).is_file()
        assert {
            "--server.address=127.0.0.1",
            "--browser.serverAddress=127.0.0.1",
            "--browser.gatherUsageStats=false",
            "--server.enableStaticServing=false",
            "--server.enableCORS=true",
            "--server.enableXsrfProtection=true",
            "--client.showErrorDetails=none",
            "--client.showErrorLinks=false",
        } <= set(command[5:])
        assert all(env[name] == "1" for name in (
            "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
        ))
        assert check is False
        return CompletedProcess(command, 7)

    monkeypatch.setattr("subprocess.run", run)
    try:
        result = cli.main(["ui"])
    except SystemExit as error:
        result = error.code
    assert result == 7
    assert os.environ["HF_HUB_OFFLINE"] == "0"


@pytest.fixture
def app():
    testing = pytest.importorskip("streamlit.testing.v1")
    from redact import __file__ as package_file

    script = Path(package_file).with_name("streamlit_app.py")
    if script.is_file():
        return testing.AppTest.from_file(str(script)).run()
    # A checkout before A11 has no interactive page.
    return testing.AppTest.from_string("").run()


def test_browser_privacy_script_is_static_and_targets_the_prompt(app):
    html = app.get("html")
    assert len(html) == 1
    assert html[0].proto.unsafe_allow_javascript
    script = html[0].proto.body
    assert ".st-key-prompt textarea" in script
    assert "spellcheck" in script and "false" in script

    app.text_area[0].set_value(SENTINEL.read_text(encoding="utf-8")).run()
    app.button[0].click().run()
    assert app.get("html")[0].proto.body == script


def _local_workspace(tmp_path, monkeypatch):
    policy = Path("config/privacy-policy-v1.0.json")
    destination = tmp_path / policy
    destination.parent.mkdir()
    destination.write_bytes(policy.read_bytes())
    monkeypatch.chdir(tmp_path)


def test_rules_preview_keeps_text_in_session_and_invalidates_it_on_edit(app, tmp_path, monkeypatch, capsys):
    from redact.scanner import MAX_INPUT_CHARS

    text = SENTINEL.read_text(encoding="utf-8").strip()
    assert not app.exception
    assert app.text_area[0].proto.max_chars == MAX_INPUT_CHARS
    _local_workspace(tmp_path, monkeypatch)
    capsys.readouterr()
    app.text_area[0].set_value(text).run()
    app.button[0].click().run()
    assert not app.exception
    assert app.text_area[0].value == text
    assert any("PRIVACY_A11_FICTIONAL" in element.value and
               "ava.private@example.invalid" not in element.value for element in app.text)
    assert all("PRIVACY_A11_FICTIONAL" not in output for output in capsys.readouterr())
    assert set(p.relative_to(tmp_path) for p in tmp_path.rglob("*")) == {
        Path("config"), Path("config/privacy-policy-v1.0.json"),
    }

    app.text_area[0].set_value("Edited fictional input").run()
    assert all("PRIVACY_A11_FICTIONAL" not in element.value for element in app.text)


def test_model_error_clears_preview_and_suppresses_input_bearing_diagnostics(
    app, monkeypatch, caplog, capsys
):
    text = SENTINEL.read_text(encoding="utf-8").strip()
    app.text_area[0].set_value(text).run()
    app.button[0].click().run()
    assert app.text

    def fail(text, *args, **kwargs):
        print(text)
        print(text, file=sys.stderr)
        logging.getLogger("test.runtime").error("%s", text)
        raise RuntimeError(text)

    monkeypatch.setattr(pipeline, "analyze", fail)
    app.selectbox[0].select("Qwen3-4B").run()
    assert not app.text
    capsys.readouterr()
    app.button[0].click().run()
    assert not app.exception
    assert app.error[0].value == "Analysis failed. Check the selected local detector setup and try again."
    assert app.text_area[0].value == text
    assert not app.text
    assert "PRIVACY_A11_FICTIONAL" not in caplog.text
    assert all("PRIVACY_A11_FICTIONAL" not in output for output in capsys.readouterr())


def test_missing_model_is_an_explicit_error_without_a_rules_fallback(app, tmp_path, monkeypatch):
    _local_workspace(tmp_path, monkeypatch)
    app.selectbox[0].select("Base Laya")
    app.text_area[0].set_value("Please email ava.private@example.invalid.").run()
    app.button[0].click().run()
    assert not app.exception
    assert "Local model unavailable" in app.error[0].value
    assert not app.text


def test_fictional_sentinel_is_reviewable_and_safe_to_use():
    text = SENTINEL.read_text(encoding="utf-8")
    assert "PRIVACY_A11_FICTIONAL" in text
    assert "@example.invalid" in text


def _click(app, label):
    return next(button for button in app.button if button.label == label).click().run()


def _download(app):
    return app.get("download_button")


def test_review_blocks_export_until_explicitly_kept(app):
    app.text_area(key="prompt").set_value("🔎 The date is May 12.").run()
    _click(app, "Analyze")
    assert app.warning[0].value == "Review required"
    assert not _download(app)

    _click(app, "Keep finding 1")
    assert not app.exception
    assert not app.warning
    assert app.text[0].value == "🔎 The date is May 12."
    assert _download(app)[0].proto.label == "Download redacted text"

    app.text_area(key="prompt").set_value("Edited fictional text.").run()
    assert not _download(app)
    assert not app.text


def test_manual_correction_targets_the_selected_unicode_occurrence(app):
    app.text_area(key="prompt").set_value("🔎 nova and nova.").run()
    _click(app, "Analyze")
    assert app.info[0].value == "No findings"
    assert _download(app)

    app.text_area(key="manual_quote").set_value("nova")
    app.number_input[0].set_value(2)
    app.selectbox(key="manual_category").select("PERSON")
    _click(app, "Add redaction")
    assert not app.exception
    assert app.text[0].value == "🔎 nova and [PERSON_1]."
    assert _download(app)

    app.text_area(key="manual_quote").set_value("nova")
    prior_view = app.session_state.review_session.result.view_id
    app.number_input[0].set_value(3)
    app.selectbox(key="manual_category").select("PERSON")
    _click(app, "Add redaction")
    assert app.error[0].value == "Choose a category and an occurrence of exact text in the original prompt."
    session = app.session_state.review_session
    assert session.result.view_id != prior_view
    assert session.export(session.result.view_id) == "🔎 nova and [PERSON_1]."
    assert app.text[0].value == "🔎 nova and [PERSON_1]."


def test_detector_switch_error_and_clear_discard_export(app, tmp_path, monkeypatch):
    _local_workspace(tmp_path, monkeypatch)
    app.text_area(key="prompt").set_value("My birthday is May 12.").run()
    _click(app, "Analyze")
    assert _download(app)

    app.selectbox(key="detector").select("Base Laya").run()
    assert not _download(app)
    assert not app.text
    _click(app, "Analyze")
    assert "Local model unavailable" in app.error[0].value
    assert not _download(app)
    assert not app.text

    app.selectbox(key="detector").select("Rules").run()
    _click(app, "Analyze")
    app.text_area(key="manual_quote").set_value("May 12")
    _click(app, "Clear")
    assert not app.exception
    assert app.text_area(key="prompt").value == ""
    assert not app.error
    assert not app.text
    assert not _download(app)
    assert "manual_quote" not in app.session_state


def test_late_automatic_response_cannot_replace_current_revision(app, monkeypatch):
    analyze = pipeline.analyze

    def deliver_late(text, policy, config, **kwargs):
        return analyze(text, policy, config, **{**kwargs, "input_revision": "old-revision"})

    monkeypatch.setattr(pipeline, "analyze", deliver_late)
    app.text_area(key="prompt").set_value("My birthday is May 12.").run()
    _click(app, "Analyze")
    assert not app.exception
    assert not app.text
    assert not _download(app)


def test_review_workflow_provides_accessible_pending_feedback(app):
    app.text_area(key="prompt").set_value("The date is May 12.").run()
    _click(app, "Analyze")
    assert any('role="status"' in html.proto.body and "Applying correction" in html.proto.body
               for html in app.get("html"))
