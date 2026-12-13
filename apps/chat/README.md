# SageMaker chat app

A small web chat UI that runs on your laptop and talks to a SageMaker real-time endpoint.
Built from [the spec](../../docs/specs/chat-app-spec.md).

![Chat app in mock mode](../../screenshots/chat-app-mock.png)

*Screenshot is from mock mode: the replies are fake and no model was called.*

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs Python 3.10+ and the packages for you
- `boto3` 1.34 or newer and `gradio` 6 or newer (exact tested versions are in `uv.lock`)

## Try it without AWS (free)

From the repo root, in PowerShell:

```powershell
cd apps\chat
$env:MOCK_MODE = "1"
uv run chat_app.py
```

Open http://127.0.0.1:7860. Press `Ctrl+C` in the terminal to stop.

## Use it with a real endpoint

> A running endpoint bills by the hour. Check the `ml.m5.xlarge` price on the
> [SageMaker pricing page](https://aws.amazon.com/sagemaker-ai/pricing/) first.

1. Create the endpoint and the invoke-only IAM user: parts A to G of the
   [console walkthrough](../../docs/milestone1-console-walkthrough.md).
2. Configure the profile yourself: `aws configure --profile sm-chat`.
3. Run the app:

```powershell
Remove-Item Env:MOCK_MODE -ErrorAction SilentlyContinue
uv run chat_app.py
```

4. **When you finish, delete the endpoint** (SageMaker AI > Endpoints > Delete). Stopping
   this app does not stop the billing.

## Settings

All settings are environment variables, listed in [.env.example](.env.example). To use a
file, copy it to `.env` (git-ignored) and run `uv run --env-file .env chat_app.py`.

## Tests

```powershell
uv run pytest
```

The tests mock `boto3`, so they need no AWS account.

## How it works

- `sm_client.py` builds the ChatML prompt, calls `InvokeEndpoint` and turns AWS errors into
  plain advice. It has no UI code, so another backend can be added later.
- `chat_app.py` is the Gradio UI. The endpoint is stateless, so every turn resends the whole
  conversation. Latency lines and error messages are removed before resending.

## Not yet verified

The app has not been run against a live endpoint. The request and response shapes follow the
spec and are tested only with mocks. `USE_CHAT_MESSAGES=1` is also untested.
