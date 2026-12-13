# Learning notes: the local chat app

The app lives in [`apps/chat/`](../apps/chat/README.md) and follows
[the spec](specs/chat-app-spec.md).

## What building it taught

- **The endpoint is stateless.** The app keeps the conversation and resends all of it on every
  turn, so the request grows as the chat gets longer.
- **A chat model sees one string.** The roles you see in a chat window become ChatML markers
  (`<|im_start|>`, `<|im_end|>`), and the model continues from an open assistant turn.
- **UI text must not reach the model.** Latency lines and error messages are shown to the user
  but removed from the history before it is sent.
- **Errors need translating.** `AccessDeniedException`, `ValidationError` and `ModelError` each
  point to a different fix. Raw AWS messages are hidden in the UI because they can contain an
  account ID, which should not appear in a screenshot.

## Where it differs from the spec

- Dependencies are managed with `uv` (`pyproject.toml` and `uv.lock`), not `requirements.txt`.
- `MOCK_MODE=1` was added so the whole UI can be tried without a paid endpoint.
- With `TEMPERATURE=0`, sampling is switched off instead of sending `do_sample: true`.

## Still to verify against a live endpoint

- The response shape of the container, including `return_full_text`.
- The `USE_CHAT_MESSAGES=1` input format.
- Real CPU latency and whether 256 new tokens finishes within the 60 second timeout.
