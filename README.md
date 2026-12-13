# SageMaker Learning Lab

My hands-on journey learning Amazon SageMaker on a personal AWS account: deploy models, train, and fine-tune, with every step documented.

> Status: work in progress. Region `us-east-1`. Costs are kept low by using small models and deleting endpoints after each session.

## Roadmap

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Deploy a pre-trained model (Qwen2.5-0.5B-Instruct on a CPU endpoint) and chat with it from my laptop | In progress |
| 2 | Deploy a GPU model | Planned |
| 3 | Run a training job | Planned |
| 4 | Fine-tune a small model (LoRA/PEFT) | Planned |
| 5 | Serve MedGemma on my own endpoint | Planned |

## What's in this repo

- `docs/` : step-by-step guides and specs written as I learn (start with `docs/milestone1-guide.md`).
- [`apps/chat/`](apps/chat/README.md) : a small local chat UI that calls my SageMaker endpoint (built and tested with mocks; not yet run against a live endpoint).
- `screenshots/` : console, CloudWatch logs and latency graphs.

## What I learned (updated as I go)

- A SageMaker Model says what to run; an endpoint configuration says where and how big; the endpoint is the running service.
- Endpoints are not public URLs: every call is signed with AWS credentials, so I use a least-privilege IAM user that can only invoke one endpoint.
- LLM endpoints are stateless; the client resends the conversation history each time.

## Run it yourself

Prerequisites: [uv](https://docs.astral.sh/uv/), an AWS account, AWS CLI v2. Setup steps are in [`apps/chat/README.md`](apps/chat/README.md), including a mock mode that needs no AWS account.

Never commit credentials. Configure a named profile locally with `aws configure --profile sm-chat`.

## Cost note

A running endpoint bills by the hour. Each guide ends with a cleanup section; always delete endpoints when done.

## License

MIT (add a LICENSE file when ready).
