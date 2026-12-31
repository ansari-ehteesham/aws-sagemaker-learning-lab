# Milestone 2: Deploy MedGemma 2 E4B on a SageMaker GPU endpoint

> **Medical disclaimer.** MedGemma is a developer/research model, not a medical device. Its output is not medical advice and must not be used to diagnose or treat anyone. This is a learning project: use only public or synthetic images and never real patient data.

**Status:** written 15 Dec 2026 (revised same day to MedGemma 2). Nothing here has been run yet. Items marked **(unverified)** must be checked while you do the steps.

## 1. The model

`google/medgemma-2-E4B-it` ([Hugging Face](https://huggingface.co/google/medgemma-2-E4B-it), [Google model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card)), released 3 Dec 2026.

| Fact | Value |
|---|---|
| Base | **Gemma 4** (E4B dense design), not Gemma 3 or 3n |
| Size | about 4.5B *effective* parameters, **about 8B total** including per-layer embeddings |
| Weights | BF16 safetensors. About 16 GB (my estimate: 8B x 2 bytes; the card gives no file size) |
| Input | text, images (also volumes, video), audio (4B only, 16 kHz, max 30 s). Output: text only |
| Context | validated to 128K tokens |
| Access | **Gated** (accept the Health AI Developer Foundations terms on the model page) |
| Software | needs `transformers >= 5.10.1`, card recommends **5.15.0+** |
| Sampling | card recommends temperature 1.0, top_p 0.95, top_k 64 |

**Why "4B" needs more than a 4B GPU.** The "effective" count is the compute per token. All ~8B parameters still have to sit in GPU memory, so plan for **16 GB of weights plus KV cache, vision/audio encoders and CUDA overhead**. The vLLM recipe for E4B says "at least 1 NVIDIA GPU with 24 GB+ (BF16)" ([vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)).

## 2. Instance choice and cost

On-demand **real-time hosting, us-east-1**, from the official AWS Price List API (read 15 Dec 2026). The [pricing page](https://aws.amazon.com/sagemaker-ai/pricing/) renders its table with JavaScript, so re-check before you spend.

| Instance | GPU memory | $/hour | 2 hours | Fit for E4B bf16 |
|---|---|---|---|---|
| `ml.g4dn.xlarge` | T4, 16 GB | $0.736 | $1.47 | **No.** 16 GB cannot hold the weights plus cache; also no bf16. |
| **`ml.g6.xlarge`** | L4, 24 GB | **$1.1267** | **$2.25** | **Fits but tight** (~16 GB weights, ~5 GB left). Works with `max-model-len` 4096-8192, images only. Try first. |
| `ml.g5.xlarge` | A10G, 24 GB | $1.408 | $2.82 | Same memory as g6; costs more. Fallback if g6 quota is refused. |
| **`ml.g6e.xlarge`** | L40S, 48 GB | **$2.6054** | **$5.21** | **Comfortable.** Room for long context, audio, several images. Fallback if g6 runs out of memory. |
| `ml.g5.12xlarge` / `ml.g6.12xlarge` | 4 GPUs, 96 GB | $7.09 / $5.752 | | Overkill. |

**Recommendation:** start on `ml.g6.xlarge` with a short context and audio disabled. If the logs show out-of-memory, delete and redeploy on `ml.g6e.xlarge`. Expect a 2-hour session to cost **$2.25 (g6) to $5.21 (g6e)**, about 2% to 4% of your credits. A forgotten endpoint costs about $27/day (g6) or $63/day (g6e).

## 3. Before you spend

### 3.1 Service Quotas (new accounts usually have 0 for GPU endpoints)
Service Quotas > AWS services > Amazon SageMaker, region **us-east-1**. Search each of `ml.g6.xlarge for endpoint usage` and `ml.g6e.xlarge for endpoint usage` (and `ml.g5.xlarge` as a third option). If *Applied quota value* is 0, select the row > **Request increase at account level** > 1. Small requests are often approved in minutes to hours, but it can take longer. Exact row names (unverified).

### 3.2 Does the Free plan allow GPU? (unverified)
The quota result and the first create attempt will show it. If you get a plan or permission error, send me the exact text.

### 3.3 Hugging Face access (you do this; never paste the token here)
1. On [google/medgemma-2-E4B-it](https://huggingface.co/google/medgemma-2-E4B-it), accept the terms.
2. Settings > Access Tokens > a **fine-grained read** token named `sagemaker-medgemma2`. Store it in a password manager.

**Risk:** in the console the token goes into the Model's environment variables as **plain text**, visible to anyone who can `DescribeModel`. Mitigations: read-only token, never screenshot it, **revoke it after the lesson**. A safer, more work route: download the weights locally, upload to your own S3 bucket, and attach them as the model artifact (the container auto-detects `/opt/ml/model`), so no token reaches AWS.

## 4. Container, and a console limitation

Gemma 4 needs a recent vLLM and transformers 5.15+. The old `vllm:0.11.2` image from my first draft is **too old**. Use the Hugging Face vLLM DLC, whose transformers version matches the card:

`763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-vllm:0.28.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04`

Source: [Hugging Face DLC list](https://huggingface.co/docs/sagemaker/en/dlcs/available). Whether this build serves Gemma 4 E4B is **unverified**; it is the best match I found (vLLM docs show Gemma 4 support, no minimum version stated).

**Catch:** it is a **CUDA 13** image. SageMaker's default GPU driver on g6/g6e is the older CUDA 12.2 stack, so the endpoint must use `al2023-ami-sagemaker-inference-gpu-4-1` (driver 580, CUDA 13.0), which is compatible with g6, g6e and g5 ([AWS driver docs](https://docs.aws.eu/sagemaker/latest/dg/inference-gpu-drivers.html)). That setting is `InferenceAmiVersion` on the endpoint configuration. AWS documents it for the API only; whether the console shows it is **unverified**. Plan:
- In the console, look in the endpoint configuration's variant "advanced" settings for an inference AMI option.
- If it is not there, create the Model in the console and the **endpoint configuration from CloudShell** (command in 5.2). Everything else stays in the console.

**Environment variables for the Model** ([names](https://aws.github.io/deep-learning-containers/vllm/configuration/); `SM_VLLM_X` becomes `--x`):

| Key | Value | Why |
|---|---|---|
| `SM_VLLM_MODEL` | `google/medgemma-2-E4B-it` | model to download |
| `HF_TOKEN` | *(your token)* | gated model |
| `SM_VLLM_DTYPE` | `bfloat16` | native precision |
| `SM_VLLM_MAX_MODEL_LEN` | `8192` | small KV cache so it fits 24 GB |
| `SM_VLLM_LIMIT_MM_PER_PROMPT` | `{"image": 2, "audio": 0}` | skip audio encoder memory. Flag from the vLLM recipe; whether the SM_ prefix handles JSON values is **unverified** |

Container: port 8080, `/ping` and `/invocations` ([DLC doc](https://aws.github.io/deep-learning-containers/vllm/deployment/sagemaker/)).

## 5. Steps

Reuse role `SageMakerLearningRole`, tag `project=sagemaker-learning` on everything. Names: model `medgemma2-e4b-model`, config `medgemma2-e4b-config`, endpoint `medgemma2-e4b-endpoint`.

### 5.1 Model (console)
SageMaker AI > Deployments & inference > Deployable models > Create. Image URI from section 4, env vars from section 4, no model artifact, role `SageMakerLearningRole`.

### 5.2 Endpoint configuration
Console if it offers the AMI option. Otherwise CloudShell (replace the role/model names as needed; the model must already exist):

```bash
aws sagemaker create-endpoint-config --region us-east-1 \
  --endpoint-config-name medgemma2-e4b-config \
  --production-variants '[{
    "VariantName":"AllTraffic",
    "ModelName":"medgemma2-e4b-model",
    "InstanceType":"ml.g6.xlarge",
    "InitialInstanceCount":1,
    "InferenceAmiVersion":"al2023-ami-sagemaker-inference-gpu-4-1",
    "ModelDataDownloadTimeoutInSeconds":900,
    "ContainerStartupHealthCheckTimeoutInSeconds":900
  }]' \
  --tags Key=project,Value=sagemaker-learning
```

The two timeouts matter: the container downloads about 16 GB and loads it before it answers `/ping`.

### 5.3 Endpoint
Create from that config. Expect **Creating** for 10 to 20 minutes. Billing starts now. Watch CloudWatch Logs `/aws/sagemaker/Endpoints/medgemma2-e4b-endpoint`.

Common failures: `ResourceLimitExceeded` = quota 0 (3.1). 401/403 from Hugging Face = terms not accepted or bad token. `CUDA out of memory` = lower `SM_VLLM_MAX_MODEL_LEN` or move to g6e. A CUDA/driver error = AMI setting missing. "Model architecture not supported" = this vLLM build is too old; tell me the log line.

## 6. Test

Start text-only to separate endpoint problems from image-format problems. The payload is OpenAI-style chat JSON (text format from the DLC docs; image part follows vLLM's multimodal chat format, **unverified** on SageMaker). `payload.json`:

```json
{
  "model": "google/medgemma-2-E4B-it",
  "max_tokens": 300,
  "temperature": 1.0,
  "top_p": 0.95,
  "messages": [
    {"role": "user", "content": "In plain language, what is hypertension?"}
  ]
}
```

Image version: set `content` to a list with `{"type":"text","text":"Describe this chest X-ray."}` and `{"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}}`. Use a base64 data URI of a public/synthetic image so the container needs no internet access.

```bash
aws sagemaker-runtime invoke-endpoint --region us-east-1 \
  --endpoint-name medgemma2-e4b-endpoint \
  --content-type application/json --body fileb://payload.json out.json
cat out.json
```

(Laptop: add `--profile cdk-deployer` if it is not the default.)

**Spec for your Claude Code (no code here):** update the Gradio app so it (a) sends the chat-messages JSON above, (b) has an image upload converted to a base64 data URI, (c) reads `choices[0].message.content`, (d) takes endpoint name and region from config, (e) shows the medical disclaimer, (f) uses the recommended sampling values. Save the spec in `docs/specs/`.

## 7. Clean up (same hour)
1. Delete endpoint `medgemma2-e4b-endpoint`.
2. Delete endpoint configuration `medgemma2-e4b-config`.
3. Delete model `medgemma2-e4b-model`.
4. **Revoke the Hugging Face token.**
5. Next day, confirm in Cost Explorer that no GPU hosting is accruing.

## 8. Portfolio
Screenshots (blur token and account ID): quota approval, InService endpoint showing the instance type, log line with model loaded, a text and an image answer, the empty endpoints list afterwards. Write down which instance you needed and why (memory maths in section 1).

## 9. Checklist
- [ ] Quota for `ml.g6.xlarge` (and `ml.g6e.xlarge`) endpoint usage is at least 1
- [ ] Accepted terms on `google/medgemma-2-E4B-it`, made a fine-grained read token
- [ ] Model, config (with AMI `al2023-ami-sagemaker-inference-gpu-4-1`) and endpoint created, all tagged
- [ ] InService; text test and image test passed
- [ ] **Deleted endpoint, config, model; revoked the token**
- [ ] Next: milestone 3 (training job)
