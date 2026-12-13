# SageMaker chat app

A small web chat UI that runs on your laptop and talks to a SageMaker real-time endpoint.
Built from [the spec](../../docs/specs/chat-app-spec.md).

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

1. Create the endpoint: section 2 of the
   [milestone 1 write-up](../../docs/milestone1-deploy-qwen-on-sagemaker.md).
2. Run the app. It uses your `default` AWS profile unless `AWS_PROFILE` is set:

```powershell
Remove-Item Env:MOCK_MODE, Env:AWS_PROFILE -ErrorAction SilentlyContinue
uv run chat_app.py
```

   Safer: create an IAM user with only the policy below, save its key with
   `aws configure --profile sm-chat`, then set `$env:AWS_PROFILE = "sm-chat"` before running.
   A leaked key for it can only chat with this one endpoint.

   ```json
   {
     "Version": "2012-10-17",
     "Statement": [{
       "Effect": "Allow",
       "Action": "sagemaker:InvokeEndpoint",
       "Resource": "arn:aws:sagemaker:us-east-1:<YOUR_ACCOUNT_ID>:endpoint/qwen25-05b-endpoint"
     }]
   }
   ```

3. **When you finish, delete the endpoint** (SageMaker AI > Endpoints > Delete). Stopping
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

## Verification

The default ChatML request has been run against a live endpoint. `USE_CHAT_MESSAGES=1` is
still untested.
