"""Tests run without AWS: the boto3 client is replaced by a mock."""

import io
import json
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError, ProfileNotFound, ReadTimeoutError

from chat_app import ERROR_MARK, LATENCY_MARK, respond, to_model_history
from sm_client import (
    MockBackend,
    SageMakerBackend,
    Settings,
    build_payload,
    build_prompt,
    describe_error,
    parse_reply,
)

HI = [{"role": "user", "content": "Hi"}]


def fake_client(generated_text):
    client = MagicMock()
    body = json.dumps([{"generated_text": generated_text}]).encode()
    client.invoke_endpoint.return_value = {"Body": io.BytesIO(body)}
    return client


def client_error(code, message="boom"):
    return ClientError({"Error": {"Code": code, "Message": message}}, "InvokeEndpoint")


def test_settings_defaults_and_overrides():
    assert Settings.from_env({}) == Settings()
    custom = Settings.from_env({"MAX_NEW_TOKENS": "32", "TEMPERATURE": "0.1", "MOCK_MODE": "1"})
    assert (custom.max_new_tokens, custom.temperature, custom.mock) == (32, 0.1, True)


def test_profile_is_only_set_when_requested():
    assert Settings.from_env({}).aws_profile is None
    assert Settings.from_env({"AWS_PROFILE": "sm-chat"}).aws_profile == "sm-chat"


def test_build_prompt_is_chatml():
    assert build_prompt(HI) == (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_payload_default_is_plain_string():
    payload = build_payload(HI, Settings())
    assert payload["inputs"] == build_prompt(HI)
    assert payload["parameters"] == {
        "max_new_tokens": 256,
        "temperature": 0.7,
        "do_sample": True,
        "return_full_text": False,
    }


def test_payload_chat_messages_and_zero_temperature():
    payload = build_payload(HI, Settings(use_chat_messages=True, temperature=0))
    assert payload["inputs"] == HI
    assert payload["parameters"] == {"max_new_tokens": 256, "do_sample": False}


@pytest.mark.parametrize(
    "generated",
    [
        "Hello!",
        "Hello!<|im_end|>",
        build_prompt(HI) + "Hello!<|im_end|>",
        [*HI, {"role": "assistant", "content": "Hello!"}],
    ],
)
def test_parse_reply(generated):
    assert parse_reply([{"generated_text": generated}], build_prompt(HI)) == "Hello!"


def test_backend_invokes_endpoint():
    client = fake_client("Hello!")
    assert SageMakerBackend(Settings(), client).reply(HI) == "Hello!"
    call = client.invoke_endpoint.call_args.kwargs
    assert call["EndpointName"] == "qwen25-05b-endpoint"
    assert call["ContentType"] == "application/json"
    assert json.loads(call["Body"])["inputs"] == build_prompt(HI)


@pytest.mark.parametrize(
    "error, expected",
    [
        (client_error("AccessDeniedException"), "Access denied"),
        (client_error("ValidationError", "Endpoint x of account y not found."), "InService"),
        (client_error("ModelError"), "CloudWatch"),
        (client_error("ThrottlingException"), "ThrottlingException"),
        (ReadTimeoutError(endpoint_url="x"), "MAX_NEW_TOKENS"),
        (ProfileNotFound(profile="sm-chat"), "aws configure"),
        (ValueError("x"), "ValueError"),
    ],
)
def test_describe_error(error, expected):
    assert expected in describe_error(error, Settings())


def test_error_message_hides_account_id():
    error = client_error("AccessDeniedException", "User arn:aws:iam::123:user/x is not allowed")
    assert "arn:aws:iam" not in describe_error(error, Settings())


def test_history_drops_latency_and_failed_turns():
    history = [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": f"Hello!{LATENCY_MARK}1.00 s</sub>"}]},
        {"role": "user", "content": "broken"},
        {"role": "assistant", "content": f"{ERROR_MARK}Access denied."},
    ]
    assert to_model_history(history) == [*HI, {"role": "assistant", "content": "Hello!"}]


def test_respond_adds_latency_and_reports_errors():
    ok = respond("Hi", [], MockBackend(delay_seconds=0), Settings())
    assert "Mock reply" in ok and LATENCY_MARK in ok

    broken = MagicMock()
    broken.reply.side_effect = client_error("ModelError")
    assert respond("Hi", [], broken, Settings()).startswith(ERROR_MARK)
