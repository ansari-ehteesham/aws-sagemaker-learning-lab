"""Gradio chat UI for the SageMaker endpoint. Needs gradio >= 6 and boto3 >= 1.34.

Run from the repo root:  uv run --project apps/chat apps/chat/chat_app.py
Add $env:MOCK_MODE = "1" first to try it without AWS.
"""

import logging
import time

import gradio as gr

from sm_client import Backend, Settings, describe_error, make_backend

# Two markers let us tell apart what the UI shows from what the model should see.
LATENCY_MARK = "\n\n<sub>⏱ "
ERROR_MARK = "⚠️ "

log = logging.getLogger("chat_app")


def text_of(content) -> str:
    """Gradio 6 stores message content as a list of parts; join the text ones."""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if part.get("type") == "text")


def to_model_history(history: list[dict]) -> list[dict]:
    """Remove UI-only text before resending history to the endpoint.

    Latency lines are cut off, and a failed turn (question plus error message)
    is dropped completely so the model never reads our error text.
    """
    messages: list[dict] = []
    for item in history:
        content = text_of(item["content"])
        if item["role"] == "assistant":
            if content.startswith(ERROR_MARK):
                if messages and messages[-1]["role"] == "user":
                    messages.pop()
                continue
            content = content.split(LATENCY_MARK)[0]
        messages.append({"role": item["role"], "content": content})
    return messages


def respond(message: str, history: list[dict], backend: Backend, settings: Settings) -> str:
    """Handle one turn: resend the whole conversation, return the reply with its latency."""
    messages = to_model_history(history) + [{"role": "user", "content": message}]
    started = time.perf_counter()
    try:
        reply = backend.reply(messages)
    except Exception as error:  # the UI should explain failures, not crash
        log.exception("Invoke failed")
        return ERROR_MARK + describe_error(error, settings)
    return f"{reply}{LATENCY_MARK}{time.perf_counter() - started:.2f} s</sub>"


def build_app(settings: Settings, backend: Backend) -> gr.ChatInterface:
    if settings.mock:
        description = "**MOCK MODE:** replies are fake and no AWS calls are made."
    else:
        description = (
            f"Endpoint `{settings.endpoint_name}` in `{settings.aws_region}`. "
            "Remember to delete the endpoint when you finish: it bills while running."
        )
    return gr.ChatInterface(
        fn=lambda message, history: respond(message, history, backend, settings),
        title="SageMaker Chat (Qwen2.5-0.5B-Instruct)",
        description=description,
        examples=["What is Amazon SageMaker?", "Explain an endpoint in one sentence."],
        analytics_enabled=False,
    )


def main() -> None:
    settings = Settings.from_env()
    app = build_app(settings, make_backend(settings))
    # 127.0.0.1 keeps the app (and your AWS access) private to this computer.
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
