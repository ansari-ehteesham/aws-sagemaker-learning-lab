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

## Attaching images

The message box has a **+** button for PNG, JPEG, WebP or GIF files (several at once). The
picture is base64-encoded into the request, because the endpoint cannot open files on your
laptop.

| Setup | What happens with an image |
|---|---|
| `MOCK_MODE=1` | Accepted. The fake reply says how many images it received, so you can try the whole flow for free. |
| Default (`API_FORMAT=hf`, Qwen2.5-0.5B) | Refused with an explanation, and nothing is sent to AWS. This model and container are text-only. |
| `API_FORMAT=openai` | Sent as OpenAI-style chat JSON (`image_url` parts holding a data URI), the layout vLLM containers use. |

### Using it with MedGemma (vLLM on a GPU endpoint)

`medgemma.env.example` holds the settings for the MedGemma endpoint from milestone 2
(`medgemma2-e4b-v3-endpoint`, `google/medgemma-2-E4B-it`). It contains no secrets.

```powershell
cd apps\chat
uv run --env-file medgemma.env.example chat_app.py
```

For another vision endpoint, copy that file and change `ENDPOINT_NAME` and `MODEL_ID`, or set
`API_FORMAT=openai` yourself.

- **Image cap.** A vLLM endpoint created with `limit_mm_per_prompt` rejects more images than
  that (this one: 2, error `At most 2 image(s) may be provided in one prompt`). `MAX_IMAGES=2`
  keeps the newest images in each request, drops older ones, and says so under the reply.
- **Resent every turn.** The endpoint remembers nothing, so kept images are re-sent each turn
  and requests grow. `MAX_IMAGE_MB` (default 3) limits each image; check the current SageMaker
  payload limit before raising it.
- **Sampling and request layout (from the MedGemma model card).** `TEMPERATURE=1.0`, `TOP_P=0.95`
  and `TOP_K=64`. With `IMAGE_FIRST=1` (the default in `openai` format) the image goes **before** the
  text, as the card advises; in my test this removed almost all "I am an AI, I cannot..." refusals.
- **Thinking switch.** In `openai` format the page has a **Thinking mode** checkbox (default set by
  `THINKING=0/1`). It adds `<|think|>` to the system prompt, allows at least 3500 new tokens, and
  shows only the final answer: the reasoning the model returns inside its reply is cut off. Answers
  take about 5 times longer. The join between reasoning and answer is found with a pattern
  (`strip_thinking` in `sm_client.py`); if it is not found, the whole text is shown, never less.
- **Safety.** `UI_NOTICE` shows a line under the title (education only, not medical advice).
  Use public or synthetic images only, never real patient data.
- **A GPU endpoint bills while it exists.** Delete it when you finish testing.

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

- The default ChatML request has been run against a live Qwen endpoint (CPU).
- `API_FORMAT=openai` has been run against a live MedGemma endpoint (16 Dec 2026): text
  questions, a synthetic image, and the 2-image cap, through the running UI.
- `USE_CHAT_MESSAGES=1` is still untested.
- The upload box and history handling were checked against a running Gradio 6.33 app.
