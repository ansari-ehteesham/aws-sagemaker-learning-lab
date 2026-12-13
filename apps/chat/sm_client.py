"""Talk to a chat model behind a SageMaker real-time endpoint. No UI code here.

Needs boto3 >= 1.34. Keeping this separate from the Gradio UI means it can be
tested without AWS, and later milestones can add another backend (for example
vLLM) without touching the UI.
"""

import json
import os
import time
from dataclasses import dataclass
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


@dataclass(frozen=True)
class Settings:
    """Everything configurable, read from environment variables (never hard-coded)."""

    endpoint_name: str = "qwen25-05b-endpoint"
    aws_profile: str | None = None  # None = boto3's default credential chain
    aws_region: str = "us-east-1"
    max_new_tokens: int = 256
    temperature: float = 0.7
    use_chat_messages: bool = False
    mock: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env
        return cls(
            endpoint_name=env.get("ENDPOINT_NAME") or cls.endpoint_name,
            aws_profile=env.get("AWS_PROFILE") or None,
            aws_region=env.get("AWS_REGION") or cls.aws_region,
            max_new_tokens=int(env.get("MAX_NEW_TOKENS") or cls.max_new_tokens),
            temperature=float(env.get("TEMPERATURE") or cls.temperature),
            use_chat_messages=env.get("USE_CHAT_MESSAGES") == "1",
            mock=env.get("MOCK_MODE") == "1",
        )


def build_prompt(messages: list[dict], system: str = SYSTEM_PROMPT) -> str:
    """Format a conversation as ChatML, the layout Qwen chat models were trained on.

    The prompt ends with an open assistant turn, so the model's continuation
    is its reply.
    """
    turns = [{"role": "system", "content": system}, *messages]
    prompt = "".join(f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n" for m in turns)
    return prompt + f"{IM_START}assistant\n"


def build_payload(messages: list[dict], settings: Settings) -> dict:
    """Build the JSON body for the Hugging Face inference container."""
    parameters = {"max_new_tokens": settings.max_new_tokens}
    if settings.temperature > 0:
        parameters.update(temperature=settings.temperature, do_sample=True)
    else:
        # Sampling needs a positive temperature, so 0 means "always pick the top token".
        parameters["do_sample"] = False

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


class Backend(Protocol):
    """Anything that can turn a conversation into the next assistant reply."""

    def reply(self, messages: list[dict]) -> str: ...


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
            config = Config(read_timeout=60, connect_timeout=10, retries={"max_attempts": 2})
            self._client = session.client("sagemaker-runtime", config=config)
        return self._client

    def reply(self, messages: list[dict]) -> str:
        payload = build_payload(messages, self.settings)
        response = self._runtime().invoke_endpoint(
            EndpointName=self.settings.endpoint_name,
            ContentType="application/json",
            Body=json.dumps(payload),
        )
        return parse_reply(json.loads(response["Body"].read()), payload["inputs"])


class MockBackend:
    """Fake replies for trying the UI without AWS, and without paying for an endpoint."""

    def __init__(self, delay_seconds: float = 0.8):
        self.delay_seconds = delay_seconds

    def reply(self, messages: list[dict]) -> str:
        time.sleep(self.delay_seconds)  # so the latency line has something to show
        turn = sum(m["role"] == "user" for m in messages)
        return (
            f'**Mock reply, no model was called.** You said: "{messages[-1]["content"]}". '
            f"This is turn {turn}, and the app would send {len(messages)} message(s) "
            "of history to the endpoint, because the endpoint remembers nothing."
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
