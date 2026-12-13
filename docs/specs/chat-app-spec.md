# Spec: local chat app for the SageMaker endpoint

Status: spec only. Claude Code writes the implementation. Location: `apps/chat/`.

## Goal
A small web chat UI on the user's laptop that talks to the SageMaker real-time endpoint `qwen25-05b-endpoint` (Qwen/Qwen2.5-0.5B-Instruct, HF PyTorch CPU inference container). It must teach the plumbing (signed calls, stateless endpoint, prompt formatting) and look good on a portfolio.

## Stack
- Python 3.10+, `gradio` (ChatInterface or Blocks), `boto3` (>= 1.34).
- UI binds to `127.0.0.1` only. No auth keys in code.

## Configuration (environment variables only)
| Var | Default | Meaning |
|-----|---------|---------|
| `ENDPOINT_NAME` | `qwen25-05b-endpoint` | SageMaker endpoint to call |
| `AWS_PROFILE` | unset (default profile) | Named profile. Recommended: `sm-chat` with least-privilege `sagemaker:InvokeEndpoint` only |
| `AWS_REGION` | `us-east-1` | Region |
| `MAX_NEW_TOKENS` | `256` | Generation cap |
| `TEMPERATURE` | `0.7` | Sampling temperature |
Provide `.env.example` with these names and no secrets.

## Behavior
1. Keep conversation history in the UI state; resend the full history on each turn (the endpoint is stateless).
2. Build the prompt in Qwen ChatML format yourself and send a plain string, because it is the most robust path with the HF toolkit container:
   `<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`
3. Request payload: `{"inputs": "<prompt>", "parameters": {"max_new_tokens": N, "temperature": T, "do_sample": true, "return_full_text": false}}`, `ContentType="application/json"`.
4. Response is `[{"generated_text": "..."}]`. Strip any trailing `<|im_end|>`. (If the container returns the prompt too, strip it.)
5. Optional alternative: message-list input `{"inputs":[{"role":"user","content":"..."}]}`. The guide says this is untested; keep it behind a flag `USE_CHAT_MESSAGES=1`, default off.
6. Show a clear, friendly error in the UI for: `AccessDeniedException` (policy/ARN mismatch), `ValidationError` endpoint not found (not InService or wrong name/region), `ModelError` (payload problem; say to check CloudWatch logs), read timeout (CPU is slow; suggest lowering max tokens).
7. Show latency per reply (seconds) under the answer; useful for the portfolio.
8. Set a boto3 read timeout (e.g. 60 s) and no automatic retry storms (`retries={"max_attempts": 2}`).

## Structure
```
apps/chat/
  chat_app.py        # Gradio UI
  sm_client.py       # build_prompt(), invoke(), error mapping (pure functions, testable)
  tests/test_sm_client.py   # pytest; mock boto3, no AWS needed
  requirements.txt
  .env.example
  README.md          # how to run on Windows PowerShell
```
Keep `sm_client.py` separate so later milestones can swap the backend.

## Later (do not build yet)
Backend abstraction so the same UI can call a vLLM container using an OpenAI-compatible `/v1/chat/completions` payload (milestone 2 or MedGemma). Design `sm_client.py` with a small `Backend` interface to make this easy.

## Acceptance
- `pytest` passes without AWS access.
- App starts with `python apps/chat/chat_app.py`, opens on `http://127.0.0.1:7860`.
- No secrets in the repo; `git status` clean of `.env`.
- README for the app lists exact PowerShell steps and a reminder to DELETE the endpoint afterwards.

## Reference docs
- SageMaker runtime invoke_endpoint: https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/sagemaker-runtime/client/invoke_endpoint.html
- HF inference toolkit: https://github.com/aws/sagemaker-huggingface-inference-toolkit
- Gradio ChatInterface: https://www.gradio.app/docs/gradio/chatinterface
