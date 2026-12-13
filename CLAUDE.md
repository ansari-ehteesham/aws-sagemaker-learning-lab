# CLAUDE.md: SageMaker Learning Lab

Read this first in every session. It tells you who the user is, what we are building, and the rules.

## Who and why
The user is a beginner at Amazon SageMaker learning hands-on on a personal AWS account. This repo is PUBLIC and doubles as a resume/portfolio piece, so code and docs must be clean, readable and safe to publish. Explain WHY, not just what, in comments and docs.

## Division of labor (important)
- Research, guides, explanations and specs are produced in the user's claude.ai project ("SageMaker Learning Lab") and arrive here as files in `docs/`.
- YOU (Claude Code) do all the coding: implement specs, run local tooling, commit.
- Do not invent AWS facts. If a spec and reality disagree, tell the user and note it in the relevant doc rather than guessing.
- Do not make the user do console steps for you, and never ask for or handle passwords, keys or tokens. The user does AWS console steps themselves.

## Roadmap
1. Deploy a pre-trained model properly (CPU). DONE.
2. Deploy a GPU model.
3. Run a training job.
4. Fine-tune a small model (LoRA/PEFT).
5. Later: serve MedGemma (E4B first) on their own endpoint.

## Current state (milestone 1)
- Region: us-east-1. Model: `Qwen/Qwen2.5-0.5B-Instruct` via the Hugging Face PyTorch inference CPU container, `HF_TASK=text-generation`.
- Milestone 1 is done (14 Dec 2026): deployed, tested with the chat app in `apps/chat/`, then the endpoint, config and model were deleted. The role `SageMakerLearningRole` remains. Ask before assuming anything else exists.
- Names used: model `qwen25-05b-chat`, config `qwen25-05b-config` (ml.m5.xlarge, 1 instance), endpoint `qwen25-05b-endpoint`.
- Write-up with steps, logs and cleanup: `docs/milestone1-deploy-qwen-on-sagemaker.md`. Chat app spec: `docs/specs/chat-app-spec.md`.

## Account and cost constraints
- AWS Free plan with limited credits; the free period ends 11 Jan 2027 unless upgraded. Region us-east-1 only.
- Before suggesting any step that costs money, state instance type, hourly price (check https://aws.amazon.com/sagemaker-ai/pricing/, never guess) and expected duration.
- Always remind the user to delete endpoints, stop notebooks and shut down Studio apps when done. Endpoints bill while running.
- Prefer the cheapest option that teaches the concept: CPU and small models first, then one GPU.
- Prefer official AWS, Hugging Face and Google docs; link them and say clearly when something is unverified.

## Conventions
- Windows 11, PowerShell. Give PowerShell commands, not bash. Paths use backslashes in prose, forward slashes in code.
- Python is managed with `uv` (not plain pip/venv): each app has a `pyproject.toml` with minimum versions and a committed `uv.lock`; use `uv sync` and `uv run`. State the SageMaker SDK / boto3 versions each piece of code needs in its README or docstring.
- Use the SageMaker Python SDK and Hugging Face / vLLM containers for deployment code; boto3 `sagemaker-runtime` for invoking endpoints.
- Layout: `docs/` (guides, specs), `apps/` (runnable apps, e.g. `apps/chat/`), `notebooks/` or `scripts/` for later milestones. No screenshots: the user does not want any published.
- Small, focused commits with clear messages. Update the README milestone table when a milestone moves.

## Security rules (PUBLIC repo)
- NEVER commit AWS access keys, secrets, `.env`, `~/.aws` contents, tokens, model weights, or AWS account IDs. Use `<YOUR_ACCOUNT_ID>` placeholders in docs.
- Authenticate with AWS profiles (the chat app uses the default profile unless `AWS_PROFILE` is set; an invoke-only `sm-chat` profile is recommended) or environment variables set outside the repo. Config via env vars, never hard-coded.
- Before every commit run `git status` and `git diff --staged` and look for secrets. If anything secret is ever committed, tell the user immediately: they must rotate the key (deleting the commit is not enough).
- Apps that serve a UI bind to 127.0.0.1 only.

## Workflow
1. User drops a research doc or spec in `docs/` (or asks you to write code from this file).
2. You read it, implement and test locally (without needing a running paid endpoint where possible, e.g. mocks). Do NOT run git commands unless the user asks; leave changes uncommitted and say which files changed.
3. You add or update short learning notes in `docs/` so the repo tells the story for a portfolio reader.
4. At the end of each session, give a short checklist: what was built, what AWS resources the user must still have running or delete, and the next step.
