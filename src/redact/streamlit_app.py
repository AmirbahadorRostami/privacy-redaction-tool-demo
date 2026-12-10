"""Review and export redacted text through the local Streamlit app."""
from pathlib import Path

import streamlit as st

from redact import pipeline
from redact.contracts import CATEGORIES, ContractError
from redact.laya_runtime import LocalLayaRuntime, quiet_runtime
from redact.policy import load_policy
from redact.scanner import MAX_INPUT_CHARS
from redact.session import ReviewSession


DETECTOR_NAMES = {"rules": "Rules", "laya-base": "Base Laya", "qwen": "Qwen3-4B"}
ERROR_MESSAGE = "Analysis failed. Check the selected local detector setup and try again."
ERROR_MESSAGES = {
    "RUNTIME_UNAVAILABLE": "Local model unavailable. Check the installed model and its inventory.",
    "INVALID_RESPONSE": "The selected detector returned an invalid response. Try again.",
}


# Keyed Streamlit containers scope the spellcheck and pre-rerun review guards.
PROMPT_PRIVACY_HTML = """
<style>
.st-key-prompt textarea:not([spellcheck="false"]),
.st-key-manual_quote textarea:not([spellcheck="false"]) { visibility: hidden; }
[data-redaction-stale], [data-redaction-pending] { display: none !important; }
[data-redaction-progress] { display: none; }
[class*="st-key-redaction_review_"]:has([data-redaction-pending]) [data-redaction-progress] {
    display: block;
}
</style>
<script>
(() => {
    const root = document.documentElement;
    if (root.dataset.redactPromptPrivacy) return;
    root.dataset.redactPromptPrivacy = "ready";

    const promptSelector = ".st-key-prompt textarea";
    const detectorSelector = ".st-key-detector [role=combobox]";
    const reviewPrefix = "st-key-redaction_review_";
    const controlsPrefix = "st-key-redaction_controls_";
    const reviewSelector = '[class*="' + reviewPrefix + '"]';
    const controlsSelector = '[class*="' + controlsPrefix + '"]';
    const manualActionSelector = '[class*="st-key-review_"] button, .st-key-submit_redaction button';
    let inputsChanged = false;
    let supersededView;
    let pendingControls;

    const widgetKey = (widget, prefix) =>
        widget && [...widget.classList].find(key => key.startsWith(prefix));
    const refresh = () => {
        for (const input of root.querySelectorAll(
            promptSelector + ', .st-key-manual_quote textarea'
        )) {
            if (input.spellcheck || input.getAttribute("spellcheck") !== "false") {
                input.spellcheck = false;
            }
        }
        for (const view of root.querySelectorAll(reviewSelector)) {
            view.toggleAttribute("data-redaction-stale",
                                 inputsChanged || widgetKey(view, reviewPrefix) === supersededView);
        }
        for (const controls of root.querySelectorAll(controlsSelector)) {
            controls.toggleAttribute("data-redaction-pending",
                                     widgetKey(controls, controlsPrefix) === pendingControls);
        }
    };
    const invalidate = () => {
        inputsChanged = true;
        refresh();
    };
    root.addEventListener("input", event => {
        if (event.target.matches(promptSelector)) invalidate();
    }, true);
    root.addEventListener("click", event => {
        const target = event.target;
        if (target.closest("[data-redaction-stale], [data-redaction-pending]")) {
            event.preventDefault();
            event.stopImmediatePropagation();
            return;
        }

        const detector = root.querySelector(detectorSelector);
        const option = target.closest("[role=option]");
        const menu = option?.closest("[role=listbox]");
        if (target.closest(".st-key-clear") ||
            (menu && menu.id === detector?.getAttribute("aria-controls") &&
             option.getAttribute("aria-selected") !== "true")) {
            invalidate();
        }
        if (target.closest(manualActionSelector)) {
            // The current controls include export and await a new server view.
            pendingControls = widgetKey(target.closest(controlsSelector), controlsPrefix);
            refresh();
        }
        if (target.closest(".st-key-analyze")) {
            supersededView = widgetKey(root.querySelector(reviewSelector), reviewPrefix);
            inputsChanged = false;
            refresh();
        }
    }, true);
    root.addEventListener("keydown", event => {
        const target = event.target;
        if (event.key === "Enter" && target.matches(detectorSelector)) {
            const option = document.getElementById(target.getAttribute("aria-activedescendant"));
            if (option && option.getAttribute("aria-selected") !== "true") invalidate();
        }
    }, true);
    new MutationObserver(refresh).observe(root, {
        childList: true, subtree: true, attributes: true, attributeFilter: ["spellcheck"]
    });
    refresh();
})();
</script>
"""


def _invalidate():
    st.session_state.review_session.reset()
    st.session_state.pop("manual_error", None)
    st.session_state.pop("analysis_error", None)


def _clear():
    st.session_state.prompt = ""
    _invalidate()


def _analyze(request, policy):
    # SDK diagnostics and exceptions can contain the original prompt or response.
    with quiet_runtime():
        runtime = None
        if request.detector_id == "laya-base":
            runtime = LocalLayaRuntime(Path("model-assets/laya-english"),
                                       Path("config/local.laya-assets.json"))
        elif request.detector_id == "qwen":
            from redact.qwen_runtime import LocalQwenRuntime

            runtime = LocalQwenRuntime(Path("model-assets/qwen/Qwen3-4B-Q4_K_M.gguf"),
                                       Path("config/local.qwen-assets.json"))
        try:
            return pipeline.analyze(request.text, policy, request.config,
                                    detector_id=request.detector_id,
                                    input_revision=request.revision, runtime=runtime)
        finally:
            if request.detector_id == "qwen":
                runtime.close()


def _set_action(view_id, finding_ids, action):
    try:
        st.session_state.review_session.set_action(view_id, finding_ids, action)
    except ContractError:
        return
    st.session_state.pop("manual_error", None)


def _add_redaction(view_id):
    session = st.session_state.review_session
    try:
        session.add_redaction(
            view_id, st.session_state.manual_quote, st.session_state.manual_occurrence,
            st.session_state.manual_category,
        )
    except ContractError:
        if session.renew_view(view_id):
            st.session_state.manual_error = ("Choose a category and an occurrence "
                                             "of exact text in the original prompt.")
    else:
        st.session_state.pop("manual_error", None)


def _show_review(session, result):
    current = result.preview
    if current.status == "ERROR":
        st.error(ERROR_MESSAGES.get(current.error_code, ERROR_MESSAGE))
        return
    if current.status == "REVIEW_REQUIRED":
        st.warning("Review required")

    st.subheader("Proposed text")
    # Prompt-derived values stay literal, including Markdown, URLs and HTML.
    st.text(current.rendered_text)
    st.html('<div data-redaction-progress role="status">Applying correction…</div>')
    with st.container(key=f"redaction_controls_{result.view_id}"):
        _show_controls(session, result)


def _show_controls(session, result):
    request = result.request
    if result.groups:
        st.subheader("Findings")
    else:
        st.info("No findings")
    for number, group in enumerate(result.groups, start=1):
        st.caption(f"Finding {number} · {group.category} · {group.action} "
                   f"· [{group.start}, {group.end})")
        st.text(request.text[group.start:group.end])
        keep, redact = st.columns(2)
        for column, action in ((keep, "KEEP"), (redact, "REDACT")):
            column.button(f"{action.title()} finding {number}",
                          key=f"review_{result.view_id}_{number}_{action}",
                          on_click=_set_action, args=(result.view_id, group.finding_ids, action))

    with st.form(f"add_redaction_{request.revision}", clear_on_submit=True, enter_to_submit=False):
        st.text_area("Exact text to redact", max_chars=MAX_INPUT_CHARS, key="manual_quote")
        st.number_input("Occurrence from the start", min_value=1, max_value=MAX_INPUT_CHARS,
                        value=1, step=1, key="manual_occurrence")
        st.selectbox("Category", CATEGORIES, index=None, key="manual_category")
        st.form_submit_button("Add redaction", key="submit_redaction",
                              on_click=_add_redaction, args=(result.view_id,))

    if "manual_error" in st.session_state:
        st.error(st.session_state.manual_error)
    if result.preview.status == "READY":
        # Defer the payload so the server rechecks the view when the download runs.
        view_id = result.view_id
        st.download_button("Download redacted text", data=lambda: session.export(view_id),
                           mime="text/plain", file_name="redacted-prompt.txt",
                           key=f"redaction_export_{view_id}", on_click="ignore")


def main():
    st.set_page_config(page_title="Privacy redaction tool")
    st.title("Privacy redaction tool")
    st.html(PROMPT_PRIVACY_HTML, unsafe_allow_javascript=True)
    if "review_session" not in st.session_state:
        st.session_state.review_session = ReviewSession()
    session = st.session_state.review_session
    detector_id = st.selectbox("Detector", pipeline.DETECTOR_IDS, format_func=DETECTOR_NAMES.__getitem__,
                               key="detector", on_change=_invalidate)
    text = st.text_area("Original prompt", max_chars=MAX_INPUT_CHARS, key="prompt",
                        on_change=_invalidate)
    analyze = st.button("Analyze", key="analyze", disabled=not text.strip())
    st.button("Clear", key="clear", on_click=_clear)

    request = session.request
    if analyze or request is not None:
        try:
            policy = load_policy(Path("config/privacy-policy-v1.0.json"))
            config = pipeline.make_config(detector_id, policy)
        except Exception:
            _invalidate()
            st.session_state.analysis_error = ERROR_MESSAGE
        else:
            if analyze:
                _invalidate()
                request = session.begin(text, detector_id, config)
                try:
                    with st.spinner("Analyzing…"):
                        detection, proposed = _analyze(request, policy)
                    session.accept(request, detection, proposed)
                except Exception:
                    if session.request is request:
                        _invalidate()
                        st.session_state.analysis_error = ERROR_MESSAGE
            elif (text, detector_id, config) != (request.text, request.detector_id, request.config):
                _invalidate()

    if "analysis_error" in st.session_state:
        st.error(st.session_state.analysis_error)
    result = session.result
    if result is not None:
        with st.container(key=f"redaction_review_{result.request.revision}"):
            _show_review(session, result)


if __name__ == "__main__":
    main()
