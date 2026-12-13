# Milestone 1: Deploy Qwen2.5-0.5B-Instruct on Amazon SageMaker and chat with it

**Summary.** I deployed a small open-source language model, `Qwen/Qwen2.5-0.5B-Instruct`, to a real-time SageMaker endpoint on a CPU instance, read its logs, called it three ways (AWS CloudShell, the AWS CLI on my laptop, and a local Gradio chat app), and then deleted everything so nothing kept billing. I did every AWS step by hand in the console to understand what each piece does.

| | |
|---|---|
| Date | 14 Dec 2026 (IST) |
| Region | us-east-1 (N. Virginia) |
| Model | `Qwen/Qwen2.5-0.5B-Instruct` from the Hugging Face Hub |
| Container | AWS Deep Learning Container `huggingface-pytorch-inference:2.6.0-transformers5.5.3-cpu-py312-ubuntu22.04` |
| Instance | `ml.m5.xlarge` (4 vCPU, CPU only), 1 instance |
| Endpoint type | Real-time, single model (SME) |
| Running time | well under 1 hour, then deleted |

## 1. Architecture

```mermaid
flowchart LR
    A[CloudShell / AWS CLI / Gradio app] -- "signed request (SigV4)" --> B[SageMaker endpoint<br/>qwen25-05b-endpoint]
    B --> C[ml.m5.xlarge instance]
    C --> D[HF inference container]
    D -- "downloads at startup" --> E[(Hugging Face Hub<br/>Qwen2.5-0.5B-Instruct)]
    C -. logs .-> F[CloudWatch Logs]
```

Three SageMaker objects, each with one job:

| Object | Name | Job |
|---|---|---|
| Model | `qwen25-05b-chat` | **What** to run: container image, environment variables, execution role |
| Endpoint configuration | `qwen25-05b-config` | **Where and how big**: instance type, instance count |
| Endpoint | `qwen25-05b-endpoint` | The **running service** you send requests to |

Keeping them separate means I can later swap the model or resize the hardware without redoing the other half.

An endpoint is **not** a public web address. Every call has to be signed with AWS credentials, so only an identity allowed to call `sagemaker:InvokeEndpoint` can use it.

## 2. Step by step

### 2.1 Safety net: a budget alert
Before creating anything that bills, I set up a budget alert in Billing and Cost Management so a forgotten resource would email me early.

### 2.2 IAM execution role
SageMaker needs permission to act for me (pull the container image, write logs). That permission bundle is an **execution role**.

- IAM > Roles > Create role > AWS service > SageMaker.
- Policy: `AmazonSageMakerFullAccess` (broad; fine for a personal learning account, not for production).
- Name: `SageMakerLearningRole`.

### 2.3 The Model
SageMaker AI > Deployments & inference > Deployable models > Create model.

- Name `qwen25-05b-chat`, role `SageMakerLearningRole`.
- Container input: *Provide model artifacts and inference image location*.
- Inference image: `763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers5.5.3-cpu-py312-ubuntu22.04`. I took it from the [AWS Deep Learning Containers list](https://aws.github.io/deep-learning-containers/reference/available_images/); it was the only Hugging Face PyTorch CPU inference image listed.
- Model artifacts (S3): left empty, because the container downloads the model itself.
- Environment variables:
  - `HF_MODEL_ID` = `Qwen/Qwen2.5-0.5B-Instruct` (which model to fetch from the Hub)
  - `HF_TASK` = `text-generation` (which pipeline to build)
- Network isolation: **off**. With it on, the container cannot reach the Hugging Face Hub and the endpoint would fail to start.
- VPC: none. Tag: `project = sagemaker-learning` (lets me filter costs by project in Billing).

### 2.4 Endpoint configuration
Deployments & inference > Endpoint configurations > Create.

- Name `qwen25-05b-config`, type *Provisioned* (real-time), not serverless.
- One production variant: model `qwen25-05b-chat`, instance type **`ml.m5.xlarge`**, initial count 1, weight 1.
- Container startup timeout: `600` seconds, so a slow model download is not mistaken for a failure.
- **Gotcha:** the form pre-selected `ml.m4.xlarge`. I changed it to `ml.m5.xlarge`. Always check the instance type; it is the field that decides the bill.

### 2.5 Endpoint (billing starts here)
Deployments & inference > Endpoints > Create endpoint.

- The newer form defaults to **Inference component (IC)**, which hosts several models on shared hardware. For one model on one machine I chose **Single model (SME)** and then *Use an existing endpoint configuration* > `qwen25-05b-config`.
- Name `qwen25-05b-endpoint`, same tag as before.
- Status went **Creating** to **InService** in roughly 5 to 10 minutes. Behind the scenes SageMaker starts an instance, pulls the container, the container downloads Qwen from the Hub, and SageMaker's `/ping` health check starts returning 200.

## 3. Reading the logs (CloudWatch)

Log group `/aws/sagemaker/Endpoints/qwen25-05b-endpoint`, one stream per instance and variant (`AllTraffic/i-...`).

What the startup logs showed:

- The model was fetched from the Hub (`Fetching 10 files: 100%`). A warning about unauthenticated requests to the Hub is harmless for a public model.
- The model server reported **0 GPUs, 4 CPUs**, and an inference address of `0.0.0.0:8080`.
- SageMaker calls `GET /ping` about every 5 seconds; a `200` means healthy. Filtering with `-ping` hides these.
- Each request appears as `POST /invocations 200`, followed by timings. My first 100-token request had a **predict time of about 16 seconds** on 4 CPUs.
- A harmless warning appeared that both `max_new_tokens` and `max_length` were set.

## 4. Testing it three ways

### 4.1 AWS CloudShell (no access keys needed)
CloudShell is a terminal inside the AWS console that is already signed in as me, so it is the quickest proof the endpoint works.

```bash
aws sagemaker-runtime invoke-endpoint \
  --region us-east-1 \
  --endpoint-name qwen25-05b-endpoint \
  --content-type application/json \
  --cli-binary-format raw-in-base64-out \
  --body '{"inputs":"What is Amazon SageMaker?","parameters":{"max_new_tokens":100}}' \
  out.json && cat out.json
```

Result: `[{"generated_text": "What is Amazon SageMaker? Amazon SageMaker is a machine learning platform ..."}]`. The reply repeats the prompt, because this container returns prompt plus completion.

### 4.2 AWS CLI from my Windows laptop (PowerShell)
PowerShell mangles quotes in JSON typed on the command line, so the request goes in a file:

```powershell
mkdir C:\Temp -Force; cd C:\Temp
Set-Content -Path payload.json -Encoding ascii -Value '{"inputs":"What is Amazon SageMaker?","parameters":{"max_new_tokens":100}}'
aws sagemaker-runtime invoke-endpoint --region us-east-1 --endpoint-name qwen25-05b-endpoint --content-type application/json --body fileb://payload.json out.json
Get-Content out.json
```

For this test I used the CLI's default profile. For anything long-lived the better practice is a dedicated IAM user whose only permission is `sagemaker:InvokeEndpoint` on this one endpoint ARN, used through a named profile (`--profile sm-chat`), so a leaked key can only chat with a tiny model.

### 4.3 Local chat app (Gradio + boto3)
A small web UI in [`apps/chat/`](../apps/chat/README.md) built with Claude Code from [a spec](specs/chat-app-spec.md). It builds the Qwen ChatML prompt, calls `InvokeEndpoint` with boto3, resends the full conversation every turn (the endpoint is stateless), shows latency per reply, and translates AWS errors into plain advice. It binds to `127.0.0.1` only and reads its settings from environment variables.

Replies took about **6 to 10 seconds**.
## 5. Cleanup and cost

Deleted in this order, then verified every list was empty:

1. Endpoint `qwen25-05b-endpoint` (this is what stops the billing)
2. Endpoint configuration `qwen25-05b-config`
3. Model `qwen25-05b-chat`

The IAM role and CloudWatch log group stay; they cost essentially nothing.

**Cost.** The endpoint ran for roughly 40 minutes on one `ml.m5.xlarge`. SageMaker bills real-time endpoints per instance-hour while they exist, so the total is a small fraction of an hour at the on-demand rate listed on the [SageMaker pricing page](https://aws.amazon.com/sagemaker-ai/pricing/). I checked Billing the next day to confirm the actual charge: *(add the number here)*.

## 6. Lessons learned

- **Model, config, endpoint** are separate objects: what, where, and running service.
- **Endpoints are private.** Calls are signed; least-privilege identities limit the damage of a leaked key.
- **LLM endpoints are stateless.** The client resends the whole conversation each turn, so requests grow as a chat gets longer.
- **A chat model sees one string.** Chat roles become ChatML markers (`<|im_start|>`, `<|im_end|>`) and the model continues from an open assistant turn.
- **Console labels change.** The menu group was "Deployments & inference" and the endpoint form defaulted to Inference components, so reading what a form actually offers beats following steps blindly.
- **Check defaults that cost money.** The instance type defaulted to a different (older) type.
- **CPU inference is slow.** About 16 s for 100 tokens on 4 CPUs, which is fine for learning the plumbing but not for production. That motivates the next milestone, a GPU endpoint.
- **Small models hallucinate.** Asked when a well-known Indian prime minister was sworn in, the 0.5B model gave a wrong date (28 Aug instead of 26 May 2014). A good reminder to verify model output and to match model size to the task.
- **Always delete, then verify.** Stopping the client does not stop the billing; deleting the endpoint does.

## 7. Reproduce it

1. Follow the console steps in section 2.
2. Run the chat app per its [README](../apps/chat/README.md). It has a mock mode that needs no AWS account.
3. Delete the endpoint, configuration and model afterwards.

Next: [Milestone 2, deploy a GPU model](../README.md#roadmap).
