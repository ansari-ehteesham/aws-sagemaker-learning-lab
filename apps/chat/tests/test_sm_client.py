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


# --- image attachments -----------------------------------------------------------

from chat_app import split_message  # noqa: E402
from sm_client import (  # noqa: E402
    ChatInputError,
    build_openai_messages,
    image_to_data_uri,
    parse_openai_reply,
)

OPENAI = Settings(api_format="openai", model_id="google/example-vision-model")
PNG_BYTES = b"\x89PNG\r\n\x1a\nfake"  # not a real picture; only the file name and size matter


def make_image(tmp_path, name="scan.png", data=PNG_BYTES):
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def file_item(path):
    """How Gradio 6 stores an attachment in the history."""
    return {"role": "user", "content": [{"type": "file", "file": {"path": path}}]}


def text_item(role, text):
    return {"role": role, "content": [{"type": "text", "text": text}]}


def test_settings_image_options_and_validation():
    s = Settings.from_env({"API_FORMAT": "openai", "MODEL_ID": "m/x", "MAX_IMAGE_MB": "1.5"})
    assert (s.api_format, s.model_id, s.max_image_bytes) == ("openai", "m/x", 1_572_864)
    assert s.supports_images and not Settings().supports_images
    assert Settings(mock=True).supports_images
    with pytest.raises(ValueError):
        Settings.from_env({"API_FORMAT": "nonsense"})


def test_image_to_data_uri(tmp_path):
    uri = image_to_data_uri(make_image(tmp_path), 1000)
    assert uri.startswith("data:image/png;base64,")


def test_image_rejects_wrong_type_and_too_big(tmp_path):
    with pytest.raises(ChatInputError, match="not a supported image"):
        image_to_data_uri(make_image(tmp_path, "notes.txt"), 1000)
    with pytest.raises(ChatInputError, match="limit"):
        image_to_data_uri(make_image(tmp_path, data=b"x" * 50), 10)
    with pytest.raises(ChatInputError, match="Could not read"):
        image_to_data_uri(tmp_path / "missing.png", 1000)


def test_openai_messages_put_images_in_content_parts():
    messages = [
        {"role": "user", "content": "Describe it", "images": ["data:image/png;base64,AAA"]},
        {"role": "assistant", "content": "A scan."},
        {"role": "user", "content": "Thanks"},
    ]
    built = build_openai_messages(messages)
    assert built[0]["role"] == "system"
    assert built[1]["content"] == [
        {"type": "text", "text": "Describe it"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
    ]
    assert built[2]["content"] == "A scan."  # text-only messages stay plain strings
    assert build_openai_messages([{"role": "user", "content": "", "images": ["u"]}])[1]["content"] == [
        {"type": "image_url", "image_url": {"url": "u"}}
    ]


def test_openai_payload_shape():
    payload = build_payload(HI, OPENAI)
    assert payload["model"] == "google/example-vision-model"
    assert payload["max_tokens"] == 256 and payload["temperature"] == 0.7
    assert payload["messages"][-1] == {"role": "user", "content": "Hi"}
    assert "inputs" not in payload
    assert "model" not in build_payload(HI, Settings(api_format="openai"))


def test_hf_format_refuses_images_with_advice():
    with pytest.raises(ChatInputError, match="API_FORMAT=openai"):
        build_payload([{"role": "user", "content": "x", "images": ["u"]}], Settings())


def test_parse_openai_reply():
    body = {"choices": [{"message": {"role": "assistant", "content": " Hello! "}}]}
    assert parse_openai_reply(body) == "Hello!"


def test_openai_backend_end_to_end_with_mock_client():
    client = MagicMock()
    body = json.dumps({"choices": [{"message": {"content": "It is a chest X-ray."}}]}).encode()
    client.invoke_endpoint.return_value = {"Body": io.BytesIO(body)}
    backend = SageMakerBackend(OPENAI, client=client)
    messages = [{"role": "user", "content": "What is this?", "images": ["data:image/png;base64,AAA"]}]
    assert backend.reply(messages) == "It is a chest X-ray."
    sent = json.loads(client.invoke_endpoint.call_args.kwargs["Body"])
    parts = {p["type"]: p for p in sent["messages"][1]["content"]}
    assert parts["image_url"]["image_url"]["url"] == "data:image/png;base64,AAA"


def test_history_merges_attachment_and_text_items(tmp_path):
    img = make_image(tmp_path)
    history = [
        file_item(img),
        text_item("user", "What is this?"),
        text_item("assistant", "A picture." + LATENCY_MARK + "1.00 s</sub>"),
    ]
    messages = to_model_history(history)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "What is this?"
    assert len(messages[0]["images"]) == 1
    assert messages[1] == {"role": "assistant", "content": "A picture."}


def test_failed_image_turn_is_dropped_from_history(tmp_path):
    history = [
        file_item(make_image(tmp_path)),
        text_item("user", "Describe it"),
        text_item("assistant", ERROR_MARK + "text-only"),
    ]
    assert to_model_history(history) == []


def test_split_message_handles_text_and_dicts():
    assert split_message("hi") == ("hi", [])
    assert split_message({"text": "hi", "files": ["a.png", {"path": "b.png"}]}) == ("hi", ["a.png", "b.png"])
    assert split_message({"text": None, "files": None}) == ("", [])


def test_respond_in_mock_mode_accepts_an_image(tmp_path):
    message = {"text": "Look", "files": [make_image(tmp_path)]}
    reply = respond(message, [], MockBackend(delay_seconds=0), Settings(mock=True))
    assert not reply.startswith(ERROR_MARK) and "1 image(s)" in reply


def test_respond_explains_when_endpoint_is_text_only(tmp_path):
    backend = SageMakerBackend(Settings(), client=MagicMock())
    reply = respond({"text": "Look", "files": [make_image(tmp_path)]}, [], backend, Settings())
    assert reply.startswith(ERROR_MARK) and "text-only" in reply
    backend._client.invoke_endpoint.assert_not_called()  # nothing was sent to AWS


def test_respond_reports_oversized_image(tmp_path):
    big = make_image(tmp_path, data=b"x" * 2048)
    reply = respond({"text": "", "files": [big]}, [], MockBackend(0), Settings(mock=True, max_image_mb=0.001))
    assert reply.startswith(ERROR_MARK) and "limit" in reply


def test_history_in_the_shape_gradio_really_sends(tmp_path):
    """Captured from a live Gradio 6.33 session: one user item holding a file dict and a string."""
    img = make_image(tmp_path)
    history = [
        {"role": "user", "content": [{"path": img}, "What is this?"]},
        {"role": "assistant", "content": "A picture." + LATENCY_MARK + "1.00 s</sub>"},
        {"role": "user", "content": ["And the colour?"]},
        {"role": "assistant", "content": "Red."},
    ]
    messages = to_model_history(history)
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "What is this?"),
        ("assistant", "A picture."),
        ("user", "And the colour?"),
        ("assistant", "Red."),
    ]
    assert len(messages[0]["images"]) == 1 and "images" not in messages[2]


# --- image cap (vLLM limit_mm_per_prompt) and sampling options ---------------------

from sm_client import limit_images  # noqa: E402


def msg(role, text, n_images=0):
    m = {"role": role, "content": text}
    if n_images:
        m["images"] = [f"img{i}" for i in range(n_images)]
    return m


def test_limit_images_is_a_no_op_without_a_limit_or_under_it():
    messages = [msg("user", "a", 2)]
    assert limit_images(messages, None) == (messages, 0)
    assert limit_images(messages, 2) == (messages, 0)


def test_limit_images_drops_the_oldest_first_and_says_so():
    messages = [msg("user", "first", 1), msg("assistant", "ok"), msg("user", "second", 1), msg("assistant", "ok"), msg("user", "third", 1)]
    out, dropped = limit_images(messages, 2)
    assert dropped == 1
    assert "images" not in out[0] and out[0]["content"].startswith("[1 earlier image(s) not resent]")
    assert out[2]["images"] == ["img0"] and out[4]["images"] == ["img0"]
    assert messages[0]["images"] == ["img0"]  # the input list is not modified


def test_limit_images_rejects_too_many_in_the_newest_message():
    with pytest.raises(ChatInputError, match="at most 2"):
        limit_images([msg("user", "x", 3)], 2)


def test_respond_reports_dropped_images(tmp_path):
    settings = Settings(mock=True, max_images=1)
    img = make_image(tmp_path)
    history = [{"role": "user", "content": [{"path": img}, "old"]}, {"role": "assistant", "content": "ok"}]
    reply = respond({"text": "new", "files": [img]}, history, MockBackend(0), settings)
    assert "1 older image(s) were not resent" in reply and "received 1 image(s)" in reply


def test_top_p_notice_and_max_images_come_from_env():
    s = Settings.from_env({"TOP_P": "0.95", "MAX_IMAGES": "2", "UI_NOTICE": "Education only"})
    assert (s.top_p, s.max_images, s.ui_notice) == (0.95, 2, "Education only")
    assert build_payload(HI, Settings(api_format="openai", top_p=0.95))["top_p"] == 0.95
    assert "top_p" not in build_payload(HI, Settings(api_format="openai"))


def test_medgemma_env_example_parses_to_the_expected_settings():
    from pathlib import Path

    env = dict(
        line.split("=", 1)
        for line in Path("medgemma.env.example").read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    )
    s = Settings.from_env(env)
    assert (s.endpoint_name, s.api_format, s.max_images, s.top_p) == ("medgemma2-e4b-v3-endpoint", "openai", 2, 0.95)


# --- card settings: image first, top_k, thinking switch ---------------------------

from sm_client import THINK_TOKEN, THINKING_MIN_TOKENS, strip_thinking  # noqa: E402

IMG_MSG = [{"role": "user", "content": "Describe it", "images": ["data:image/png;base64,AAA"]}]


def part_types(payload):
    return [p["type"] for p in payload["messages"][-1]["content"]]


def test_images_go_before_the_text_by_default_in_openai_format():
    assert part_types(build_payload(IMG_MSG, OPENAI)) == ["image_url", "text"]
    assert part_types(build_payload(IMG_MSG, Settings(api_format="openai", image_first=False))) == ["text", "image_url"]


def test_image_first_env_switch():
    assert Settings.from_env({}).image_first is True
    assert Settings.from_env({"IMAGE_FIRST": "0"}).image_first is False


def test_top_k_is_sent_only_when_set():
    assert build_payload(HI, Settings(api_format="openai", top_k=64))["top_k"] == 64
    assert "top_k" not in build_payload(HI, OPENAI)
    assert Settings.from_env({"TOP_K": "64"}).top_k == 64


def test_thinking_switch_changes_system_prompt_and_token_budget():
    off = build_payload(HI, OPENAI)
    on = build_payload(HI, OPENAI, thinking=True)
    assert off["messages"][0]["content"] == "You are a helpful assistant."
    assert on["messages"][0]["content"] == THINK_TOKEN + "You are a helpful assistant."
    assert on["max_tokens"] >= THINKING_MIN_TOKENS and off["max_tokens"] == 256
    # the configured default applies when the switch passes None, and the switch overrides it
    assert build_payload(HI, Settings(api_format="openai", thinking=True))["messages"][0]["content"].startswith(THINK_TOKEN)
    assert not build_payload(HI, Settings(api_format="openai", thinking=True), thinking=False)["messages"][0]["content"].startswith(THINK_TOKEN)
    assert Settings.from_env({"THINKING": "1"}).thinking is True


def test_hf_format_ignores_the_new_options():
    payload = build_payload(HI, Settings(top_k=64, thinking=True), thinking=True)
    assert "top_k" not in payload["parameters"] and payload["inputs"] == build_prompt(HI)


def test_strip_thinking_keeps_only_the_final_answer():
    trace = "thought\n1.  **Analyze:** a chest X-ray.\n    *   *Initial thought:* Looks clear.\n\n2.  **Draft the answer.**"
    # real replies glue the answer straight onto the end of the reasoning, with no line break
    assert strip_thinking(trace + "Based on the X-ray, the lungs are clear.\n\n**Summary:** Normal.") == (
        "Based on the X-ray, the lungs are clear.\n\n**Summary:** Normal."
    )
    # closing quote before the answer, and bold marks before it (both seen in real replies)
    assert strip_thinking('thought\nSay "no abnormalities found."Based on the image, nothing is abnormal.') == (
        "Based on the image, nothing is abnormal."
    )
    assert strip_thinking("thought\nDo this.\n7.  **Generate the final output.**Based on the scan, there are findings.") == (
        "Based on the scan, there are findings."
    )


def test_strip_thinking_never_loses_text():
    assert strip_thinking("A normal reply.") == "A normal reply."  # not a thinking reply
    assert strip_thinking("thought\nno obvious join here") == "no obvious join here"


def test_openai_reply_has_thinking_removed():
    body = {"choices": [{"message": {"content": "thought\nReasoning here.\n\n3.  **Final.**Based on the scan, all is well."}}]}
    assert parse_openai_reply(body) == "Based on the scan, all is well."


def test_respond_passes_the_thinking_switch_to_the_backend():
    backend = MagicMock()
    backend.reply.return_value = "ok"
    respond("Hi", [], backend, Settings(), thinking=True)
    assert backend.reply.call_args.args[1] is True
    respond("Hi", [], backend, Settings())  # no switch: default call, backend decides
    assert len(backend.reply.call_args.args) == 1


def test_mock_reply_mentions_thinking():
    assert "Thinking mode was ON" in respond("Hi", [], MockBackend(0), Settings(mock=True), thinking=True)


def test_thinking_reply_without_the_thought_prefix_is_still_stripped_when_expected():
    # seen in real replies: the reasoning starts straight away, with no leading "thought"
    text = "Thinking Process:\n\n1.  **Analyze the Request:** is there a pneumothorax?\n2.  **Draft.**Based on the X-ray, there is none."
    assert strip_thinking(text, expect_thinking=True) == "Based on the X-ray, there is none."
    assert strip_thinking(text) == text  # not expected, no prefix: left alone
    body = {"choices": [{"message": {"content": text}}]}
    assert parse_openai_reply(body, thinking=True) == "Based on the X-ray, there is none."
    assert parse_openai_reply(body) == text


def test_backend_strips_reasoning_only_when_thinking_was_requested():
    text = "Thinking Process:\n\n1.  **Analyze.**\n2.  **Draft.**Based on the scan, all is well."
    client = MagicMock()
    client.invoke_endpoint.side_effect = lambda **kw: {"Body": io.BytesIO(json.dumps({"choices": [{"message": {"content": text}}]}).encode())}
    backend = SageMakerBackend(OPENAI, client=client)
    assert backend.reply(HI, thinking=True) == "Based on the scan, all is well."
    assert backend.reply(HI) == text


def test_short_answers_that_start_with_yes_or_no_are_found():
    # real tails of thinking replies to "Start with Yes or No" questions
    a = 'thought\n3.  **Formulate the answer:**\n    *   Start with "No".\n    *   Reason: lungs fully expanded.No. The lung fields appear fully expanded.'
    b = "thought\n5.  **Final check:**\n    *   One short reason? Yes.No, the heart size appears to be within normal limits."
    assert strip_thinking(a) == "No. The lung fields appear fully expanded."
    assert strip_thinking(b) == "No, the heart size appears to be within normal limits."
