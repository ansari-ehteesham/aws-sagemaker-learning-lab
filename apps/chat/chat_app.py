"""Gradio chat UI for the SageMaker endpoint. Needs gradio >= 6 and boto3 >= 1.34.

Run from the repo root:  uv run --project apps/chat apps/chat/chat_app.py
Add $env:MOCK_MODE = "1" first to try it without AWS.
"""

import logging
import time

import gradio as gr

from sm_client import Backend, Settings, describe_error, image_to_data_uri, limit_images, make_backend

# Two markers let us tell apart what the UI shows from what the model should see.
LATENCY_MARK = "\n\n<sub>⏱ "
ERROR_MARK = "⚠️ "

log = logging.getLogger("chat_app")


def _parts(content) -> list:
    """Normalise a history item's content to a list of parts.

    Gradio 6 (checked live) sends a user turn as one list that mixes file dicts and
    plain strings, e.g. `[{"path": "...png"}, "What is this?"]`; assistant turns and
    text-only turns are plain strings. Typed parts such as `{"type": "text", ...}`
    and `{"type": "file", "file": {...}}` are accepted as well.
    """
    if isinstance(content, (str, dict)):
        return [content]
    return list(content)


def text_of(content) -> str:
    """The text of a history item, with any attachments left out."""
    texts = []
    for part in _parts(content):
        if isinstance(part, str):
            texts.append(part)
        elif part.get("type") == "text":
            texts.append(part.get("text", ""))
    return "".join(texts)


def file_paths_of(content) -> list[str]:
    """Paths of the files attached in a history item's content."""
    paths = []
    for part in _parts(content):
        if isinstance(part, dict):
            if part.get("type") == "file":
                paths.append(part["file"]["path"])
            elif "path" in part:
                paths.append(part["path"])
    return paths


def to_model_history(history: list[dict], settings: Settings | None = None) -> list[dict]:
    """Turn Gradio's history into the messages the endpoint should see.

    - Latency lines are cut off, and a failed turn (question plus error message)
      is dropped completely so the model never reads our error text.
    - Gradio stores a turn with attachments as several user items in a row (one per
      file, one for the text); they are merged back into one message with `images`.
    - The endpoint remembers nothing, so earlier images are re-encoded and resent
      every turn, which makes later requests bigger.
    """
    settings = settings or Settings()
    messages: list[dict] = []
    for item in history:
        content = text_of(item["content"])
        if item["role"] == "assistant":
            if content.startswith(ERROR_MARK):
                if messages and messages[-1]["role"] == "user":
                    messages.pop()
                continue
            messages.append({"role": "assistant", "content": content.split(LATENCY_MARK)[0]})
            continue
        images = [image_to_data_uri(p, settings.max_image_bytes) for p in file_paths_of(item["content"])]
        if messages and messages[-1]["role"] == "user":
            previous = messages[-1]
            previous["content"] = "\n".join(t for t in (previous["content"], content) if t)
            if images:
                previous["images"] = previous.get("images", []) + images
        else:
            messages.append({"role": "user", "content": content, **({"images": images} if images else {})})
    return messages


def split_message(message: str | dict) -> tuple[str, list[str]]:
    """Gradio passes a dict with `text` and `files` when the upload box is on, else a string."""
    if isinstance(message, str):
        return message, []
    files = [f if isinstance(f, str) else f["path"] for f in message.get("files") or []]
    return message.get("text") or "", files


def respond(
    message: str | dict,
    history: list[dict],
    backend: Backend,
    settings: Settings,
    thinking: bool | None = None,
) -> str:
    """Handle one turn: resend the whole conversation, return the reply with its latency.

    `thinking` is the UI switch; None means "use the configured default".
    """
    text, files = split_message(message)
    started = time.perf_counter()
    try:
        new = {"role": "user", "content": text}
        if files:
            new["images"] = [image_to_data_uri(p, settings.max_image_bytes) for p in files]
        messages, dropped = limit_images(to_model_history(history, settings) + [new], settings.max_images)
        reply = backend.reply(messages) if thinking is None else backend.reply(messages, thinking)
    except Exception as error:  # the UI should explain failures, not crash
        log.exception("Invoke failed")
        return ERROR_MARK + describe_error(error, settings)
    if dropped:
        reply += (
            f"\n\nℹ️ This model accepts {settings.max_images} image(s) per request, so "
            f"{dropped} older image(s) were not resent and the model cannot see them."
        )
    return f"{reply}{LATENCY_MARK}{time.perf_counter() - started:.2f} s</sub>"


def build_app(settings: Settings, backend: Backend) -> gr.ChatInterface:
    if settings.mock:
        description = "**MOCK MODE:** replies are fake and no AWS calls are made. Image attachments are accepted."
    else:
        description = (
            f"Endpoint `{settings.endpoint_name}` in `{settings.aws_region}`. "
            "Remember to delete the endpoint when you finish: it bills while running."
        )
        if settings.supports_images:
            description += f" Images up to {settings.max_image_mb:g} MB can be attached."
        else:
            description += (
                " This setup is text-only: an attached image is refused with an explanation "
                "(images need `API_FORMAT=openai` and an image-capable model)."
            )
    if settings.ui_notice:
        description += f"\n\n{settings.ui_notice}"
    model_name = settings.model_id.split("/")[-1] if settings.model_id else "Qwen2.5-0.5B-Instruct"
    # The thinking switch only means something for the vLLM (openai) format, and for the mock.
    switch = []
    if settings.api_format == "openai" or settings.mock:
        switch = [
            gr.Checkbox(
                label="Thinking mode (slower, about 5x longer; the reasoning is hidden, only the answer is shown)",
                value=settings.thinking,
            )
        ]
    examples = [
        {"text": "What is Amazon SageMaker?", "files": []},
        {"text": "Explain an endpoint in one sentence.", "files": []},
    ]
    return gr.ChatInterface(
        fn=lambda message, history, thinking=None: respond(message, history, backend, settings, thinking),
        additional_inputs=switch or None,
        multimodal=True,
        textbox=gr.MultimodalTextbox(
            file_types=["image"],
            file_count="multiple",
            sources=["upload"],
            placeholder="Type a message, or attach an image with the + button",
        ),
        title=f"SageMaker Chat ({model_name})",
        description=description,
        examples=[[e, settings.thinking] for e in examples] if switch else examples,
        analytics_enabled=False,
    )


def main() -> None:
    settings = Settings.from_env()
    app = build_app(settings, make_backend(settings))
    # 127.0.0.1 keeps the app (and your AWS access) private to this computer.
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
