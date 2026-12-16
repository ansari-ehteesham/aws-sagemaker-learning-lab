"""Talk to a chat model behind a SageMaker real-time endpoint. No UI code here.

Needs boto3 >= 1.34. Keeping this separate from the Gradio UI means it can be
tested without AWS, and later milestones can add another backend (for example
vLLM) without touching the UI.
"""

import base64
import json
import mimetypes
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import (
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ProfileNotFound,
    ReadTimeoutError,
)

SYSTEM_PROMPT = "You are a helpful assistant."
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

# The two request layouts this app can speak:
#   "hf"     - Hugging Face inference container, text only: {"inputs": ..., "parameters": ...}
#   "openai" - OpenAI-style chat JSON as used by vLLM containers (the layout planned for
#              MedGemma): {"messages": [...]}. This is the one that can carry images.
API_FORMATS = ("hf", "openai")
IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")


class ChatInputError(Exception):
    """Something is wrong with what the user sent. The text is safe to show in the chat."""


@dataclass(frozen=True)
class Settings:
    """Everything configurable, read from environment variables (never hard-coded)."""

    endpoint_name: str = "qwen25-05b-endpoint"
    aws_profile: str | None = None  # None = boto3's default credential chain
    aws_region: str = "us-east-1"
    max_new_tokens: int = 256
    temperature: float = 0.7
    use_chat_messages: bool = False
    api_format: str = "hf"
    model_id: str | None = None  # sent as "model" in openai format, and shown in the UI title
    max_image_mb: float = 3.0
    max_images: int | None = None  # per request; None = no limit (vLLM can cap it, e.g. 2)
    top_p: float | None = None  # only sent in openai format
    top_k: int | None = None  # only sent in openai format
    image_first: bool = True  # openai format: put images before the text (the MedGemma card advises it)
    thinking: bool = False  # default for the UI's thinking switch (openai format)
    ui_notice: str | None = None  # extra line under the page title
    mock: bool = False

    @property
    def max_image_bytes(self) -> int:
        return int(self.max_image_mb * 1024 * 1024)

    @property
    def supports_images(self) -> bool:
        return self.mock or self.api_format == "openai"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        api_format = env.get("API_FORMAT") or cls.api_format
        if api_format not in API_FORMATS:
            raise ValueError(f"API_FORMAT must be one of {API_FORMATS}, got {api_format!r}")
        return cls(
            endpoint_name=env.get("ENDPOINT_NAME") or cls.endpoint_name,
            aws_profile=env.get("AWS_PROFILE") or None,
            aws_region=env.get("AWS_REGION") or cls.aws_region,
            max_new_tokens=int(env.get("MAX_NEW_TOKENS") or cls.max_new_tokens),
            temperature=float(env.get("TEMPERATURE") or cls.temperature),
            use_chat_messages=env.get("USE_CHAT_MESSAGES") == "1",
            api_format=api_format,
            model_id=env.get("MODEL_ID") or None,
            max_image_mb=float(env.get("MAX_IMAGE_MB") or cls.max_image_mb),
            max_images=int(env["MAX_IMAGES"]) if env.get("MAX_IMAGES") else None,
            top_p=float(env["TOP_P"]) if env.get("TOP_P") else None,
            top_k=int(env["TOP_K"]) if env.get("TOP_K") else None,
            image_first=env.get("IMAGE_FIRST") != "0",
            thinking=env.get("THINKING") == "1",
            ui_notice=env.get("UI_NOTICE") or None,
            mock=env.get("MOCK_MODE") == "1",
        )


def image_to_data_uri(path: str | Path, max_bytes: int) -> str:
    """Read an image file and return it as a base64 data URI (`data:image/png;base64,...`).

    The endpoint cannot open files on this laptop, so the picture travels inside the
    request body. Base64 makes it about a third bigger, hence the size limit.
    """
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0]
    if mime not in IMAGE_TYPES:
        raise ChatInputError(f"`{path.name}` is not a supported image. Use PNG, JPEG, WebP or GIF.")
    try:
        data = path.read_bytes()
    except OSError:
        raise ChatInputError(f"Could not read `{path.name}`. Attach it again.") from None
    if len(data) > max_bytes:
        raise ChatInputError(
            f"`{path.name}` is {len(data) / 1024 / 1024:.1f} MB; the limit is "
            f"{max_bytes / 1024 / 1024:g} MB (`MAX_IMAGE_MB`). Use a smaller image."
        )
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def has_images(messages: list[dict]) -> bool:
    return any(m.get("images") for m in messages)


def limit_images(messages: list[dict], max_images: int | None) -> tuple[list[dict], int]:
    """Keep at most `max_images` images per request, dropping the OLDEST first.

    The endpoint remembers nothing, so every earlier image is resent each turn; a model
    that accepts only N images per prompt would reject the request once the chat holds
    more. Returns the messages and how many images were dropped. Too many images in the
    newest message alone cannot be fixed by dropping history, so that is an error.
    """
    if max_images is None:
        return messages, 0
    if len(messages[-1].get("images", [])) > max_images:
        raise ChatInputError(f"This model accepts at most {max_images} image(s) per request. Attach fewer.")
    excess = sum(len(m.get("images", [])) for m in messages) - max_images
    dropped = max(excess, 0)
    out = []
    for m in messages:
        images = m.get("images", [])
        remove = min(excess, len(images)) if excess > 0 else 0
        if remove:
            excess -= remove
            note = f"[{remove} earlier image(s) not resent]"
            m = {**m, "images": images[remove:], "content": f"{note} {m['content']}".strip()}
            if not m["images"]:
                del m["images"]
        out.append(m)
    return out, dropped


def build_prompt(messages: list[dict], system: str = SYSTEM_PROMPT) -> str:
    """Format a conversation as ChatML, the layout Qwen chat models were trained on.

    The prompt ends with an open assistant turn, so the model's continuation
    is its reply.
    """
    turns = [{"role": "system", "content": system}, *messages]
    prompt = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in turns)
    return prompt + f"{IM_START}assistant\n"


def _sampling(settings: Settings) -> dict:
    """Temperature 0 means "always pick the top token", which needs sampling switched off."""
    if settings.temperature > 0:
        return {"temperature": settings.temperature, "do_sample": True}
    return {"do_sample": False}


def build_openai_messages(
    messages: list[dict], system: str = SYSTEM_PROMPT, image_first: bool = False
) -> list[dict]:
    """Convert our messages to OpenAI-style chat messages, with images as data-URI parts.

    A message with images becomes a list of parts (the images before the text when
    `image_first`, else text first); a text-only message stays a plain string.
    """
    out = [{"role": "system", "content": system}]
    for m in messages:
        if m.get("images"):
            text = [{"type": "text", "text": m["content"]}] if m["content"] else []
            images = [{"type": "image_url", "image_url": {"url": uri}} for uri in m["images"]]
            out.append({"role": m["role"], "content": images + text if image_first else text + images})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


THINK_TOKEN = "<|think|>"  # at the very start of the system prompt it switches thinking on
THINKING_MIN_TOKENS = 3500  # thinking replies are about 5 times longer, so allow room
# The reasoning comes back inside the reply, after the word "thought", and the final
# answer follows it with no line break, e.g. "...no acute findings.Based on the X-ray...".
# A sentence end (. ! ? or a closing bracket, optionally followed by quote or bold marks)
# glued straight onto a capitalised word ("...done.Based on...", "...done.No, the...") marks the join. Markdown such as "*Initial thought:*"
# is not a sentence end, so it is not matched.
_GLUE = re.compile(
    r"(?:(?<=[.!?)])|(?<=[.!?][\"'*])|(?<=[.!?][\"'*][\"'*]))(?=[A-Z][a-z]+(?: [a-z]|, [a-z]|\. [A-Z]))"
)


def strip_thinking(text: str, expect_thinking: bool = False) -> str:
    """Return only the final answer from a thinking-mode reply.

    Replies usually start with the word "thought", but some start straight with the
    reasoning ("Thinking Process:", "1. **Analyze...**"). So when the caller knows thinking
    was requested (`expect_thinking`), the join is searched for either way.

    The first join wins: wrongly keeping a little reasoning is better than cutting off
    part of the real answer. If no join is found the text is returned whole (minus a
    leading "thought"), so nothing is lost.
    """
    has_prefix = text.startswith("thought")
    if not (has_prefix or expect_thinking):
        return text
    body = text[len("thought") :].lstrip("\n") if has_prefix else text
    join = _GLUE.search(body)
    return body[join.start() :].strip() if join else body.strip()


def build_payload(messages: list[dict], settings: Settings, thinking: bool | None = None) -> dict:
    """Build the JSON body for the endpoint, in the layout `settings.api_format` selects.

    `thinking` overrides `settings.thinking` for one request (the UI switch).
    """
    if settings.api_format == "openai":
        think = settings.thinking if thinking is None else thinking
        system = (THINK_TOKEN if think else "") + SYSTEM_PROMPT
        payload: dict = {
            "messages": build_openai_messages(messages, system, settings.image_first),
            "max_tokens": max(settings.max_new_tokens, THINKING_MIN_TOKENS) if think else settings.max_new_tokens,
            "temperature": settings.temperature,
        }
        if settings.top_p is not None:
            payload["top_p"] = settings.top_p
        if settings.top_k is not None:
            payload["top_k"] = settings.top_k
        if settings.model_id:
            payload["model"] = settings.model_id
        return payload

    if has_images(messages):
        raise ChatInputError(
            "This endpoint setup is text-only, so the image was not sent. Images need an "
            "image-capable model behind a vLLM-style container: set `API_FORMAT=openai` "
            "(see the README). Send your question without the image."
        )

    parameters = {"max_new_tokens": settings.max_new_tokens, **_sampling(settings)}
    if settings.use_chat_messages:
        # Untested path: the container formats the chat itself.
        return {"inputs": messages, "parameters": parameters}

    parameters["return_full_text"] = False
    return {"inputs": build_prompt(messages), "parameters": parameters}


def parse_reply(body: list, prompt: object) -> str:
    """Pull the reply text out of `[{"generated_text": ...}]`."""
    generated = body[0]["generated_text"]
    if isinstance(generated, list):  # message-list input returns the whole conversation
        generated = generated[-1]["content"]
    elif isinstance(prompt, str) and generated.startswith(prompt):
        generated = generated[len(prompt) :]  # container ignored return_full_text=False
    return generated.split(IM_END)[0].strip()


def parse_openai_reply(body: dict, thinking: bool = False) -> str:
    """Pull the reply text out of `{"choices": [{"message": {"content": ...}}]}`.

    With `thinking`, the reasoning that comes back inside the reply is removed.
    """
    return strip_thinking(body["choices"][0]["message"]["content"].strip(), expect_thinking=thinking)


class Backend(Protocol):
    """Anything that can turn a conversation into the next assistant reply."""

    def reply(self, messages: list[dict], thinking: bool | None = None) -> str: ...


class SageMakerBackend:
    """Calls the endpoint with a SigV4-signed request (boto3 does the signing)."""

    def __init__(self, settings: Settings, client=None):
        self.settings = settings
        self._client = client  # tests pass a mock here

    def _runtime(self):
        # Created on first use, so a missing profile shows up as a message in the
        # chat window instead of crashing the app at start-up.
        if self._client is None:
            session = boto3.Session(
                profile_name=self.settings.aws_profile,
                region_name=self.settings.aws_region,
            )
            # CPU generation is slow, so wait up to 60 s, and retry only a little:
            # every retry makes the small instance generate the same answer again.
            # Thinking replies are long, so the openai (GPU) format waits twice as long.
            read_timeout = 120 if self.settings.api_format == "openai" else 60
            config = Config(read_timeout=read_timeout, connect_timeout=10, retries={"max_attempts": 2})
            self._client = session.client("sagemaker-runtime", config=config)
        return self._client

    def reply(self, messages: list[dict], thinking: bool | None = None) -> str:
        payload = build_payload(messages, self.settings, thinking)
        response = self._runtime().invoke_endpoint(
            EndpointName=self.settings.endpoint_name,
            ContentType="application/json",
            Body=json.dumps(payload),
        )
        body = json.loads(response["Body"].read())
        if self.settings.api_format == "openai":
            return parse_openai_reply(body, thinking=self.settings.thinking if thinking is None else thinking)
        return parse_reply(body, payload["inputs"])


class MockBackend:
    """Fake replies for trying the UI without AWS, and without paying for an endpoint."""

    def __init__(self, delay_seconds: float = 0.8):
        self.delay_seconds = delay_seconds

    def reply(self, messages: list[dict], thinking: bool | None = None) -> str:
        time.sleep(self.delay_seconds)  # so the latency line has something to show
        turn = sum(m["role"] == "user" for m in messages)
        images = sum(len(m.get("images", [])) for m in messages)
        image_note = f" It received {images} image(s) in the history." if images else ""
        image_note += " Thinking mode was ON." if thinking else ""
        return (
            f'**Mock reply, no model was called.** You said: "{messages[-1]["content"]}". '
            f"This is turn {turn}, and the app would send {len(messages)} message(s) "
            f"of history to the endpoint, because the endpoint remembers nothing.{image_note}"
        )


def make_backend(settings: Settings) -> Backend:
    return MockBackend() if settings.mock else SageMakerBackend(settings)


def describe_error(error: Exception, settings: Settings) -> str:
    """Turn an AWS exception into a short message that says what to do next.

    Raw AWS error text is deliberately left out: it can contain the account ID,
    which should not be shown or shared by accident.
    """
    name = settings.endpoint_name
    profile = settings.aws_profile or "default"
    if isinstance(error, ChatInputError):
        return str(error)  # written by this app, so it is safe to show as is
    if isinstance(error, ProfileNotFound):
        return (
            f"AWS profile `{profile}` does not exist on this machine. "
            f"Create it with `aws configure --profile {profile}`."
        )
    if isinstance(error, NoCredentialsError):
        return f"No credentials found for AWS profile `{profile}`. Run `aws configure --profile {profile}`."
    if isinstance(error, ReadTimeoutError):
        return "The endpoint took too long to answer. CPU generation is slow: try a lower `MAX_NEW_TOKENS`."
    if isinstance(error, (EndpointConnectionError, ConnectTimeoutError)):
        return f"Could not reach AWS in `{settings.aws_region}`. Check your internet connection and region."
    if isinstance(error, ClientError):
        code = error.response.get("Error", {}).get("Code", "")
        message = error.response.get("Error", {}).get("Message", "")
        if code == "AccessDeniedException":
            return (
                "Access denied. The IAM policy must allow `sagemaker:InvokeEndpoint` on the ARN of "
                f"`{name}` in `{settings.aws_region}`."
            )
        if code == "ValidationError" and "not found" in message.lower():
            return (
                f"Endpoint `{name}` was not found in `{settings.aws_region}`. "
                "Check the name and region, and that its status is InService."
            )
        if code == "ModelError":
            return (
                "The model container returned an error, often a payload problem. "
                f"Check CloudWatch log group `/aws/sagemaker/Endpoints/{name}`."
            )
        return f"AWS returned `{code or 'an unknown error'}`. See the terminal for details."
    return f"Unexpected {type(error).__name__}. See the terminal for details."
