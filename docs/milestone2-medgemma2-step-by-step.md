# Milestone 2, step by step: deploy MedGemma 2 E4B on a SageMaker GPU endpoint

> **Medical disclaimer.** MedGemma is a developer/research model, not a medical device. Nothing it says is medical advice, and it must not be used to diagnose or treat anyone. Use only public or synthetic images, never real patient data.

This is the detailed walkthrough. The shorter reference with the cost table is [milestone2-medgemma-gpu-guide.md](milestone2-medgemma-gpu-guide.md). Written 16 Dec 2026. Anything marked **(unverified)** I could not confirm from documentation; the step tells you what to look for.

**What you will build.** One SageMaker real-time endpoint on a GPU that runs `google/medgemma-2-E4B-it` (text + image in, text out), which you call from CloudShell/CLI. Then you delete everything.

**Time and cost.** About 60 to 90 minutes. Endpoint billing starts when you create the endpoint (not when you create the Model or Config). On `ml.g6.xlarge` at **$1.1267/hour** a 1.5-hour session costs about **$1.70**; on the fallback `ml.g6e.xlarge` at **$2.6054/hour** about **$3.91**. Prices are us-east-1 on-demand real-time hosting from the AWS Price List API (15 Dec 2026). Your credits are ~$131.

---

## Part 0. Where you are now (from your screenshots)

| Check | What your screenshots show | Meaning |
|---|---|---|
| `ml.g6.xlarge for endpoint usage` | applied quota **1**, utilization 0 | You may run **one** g6.xlarge endpoint. No increase needed. |
| `ml.g6e.xlarge for endpoint usage` | applied quota **1**, utilization 0 | You may run one g6e.xlarge. Fallback is ready. |
| `ml.g5.xlarge for endpoint usage` | applied quota **2**, default 1, utilization 0 | You may run two. Third option. |
| Hugging Face tokens page | one fine-grained token `llm-api-token` (made Nov 8) | See Part 2. I recommend a **new** token for this lab. |

Because the quotas are already 1 or higher, **section 3.1 of the older guide (quota requests) is done**. Also: this shows the account can hold GPU quotas, but whether the Free plan lets the instance actually *launch* is still **unconfirmed**; you will find out at Step 5.

**Privacy note for your public repo:** your AWS console header shows your account ID. If you reuse these screenshots, crop or blur it.

---

## Part 1. Concepts you need (read once)

**1. Why "E4B" needs a ~24 GB GPU.** "E4B" means about 4.5B *effective* parameters (the compute used per token). But the model file has about **8B parameters in total** (extra "per-layer embeddings"). All of them must be in GPU memory. At bf16 each parameter is 2 bytes: 8B x 2 = about **16 GB** (my estimate; the model card gives no file size). On top of that you need memory for the KV cache (the model's short-term memory of the conversation), the image/audio encoders and CUDA itself. A 16 GB T4 cannot do it; a 24 GB L4 can, tightly; a 48 GB L40S has lots of room.

**2. GPU families.** `ml.g6.xlarge` = 1 NVIDIA **L4** (24 GB). `ml.g6e.xlarge` = 1 **L40S** (48 GB). `ml.g5.xlarge` = 1 **A10G** (24 GB). Same size card as g6 but pricier ($1.408/h), so g6 first.

**3. The three SageMaker objects** (same as milestone 1): Model (what to run), Endpoint configuration (what hardware), Endpoint (the running, billing service).

**4. vLLM.** A fast inference server for LLMs. The container starts vLLM; vLLM downloads the model from Hugging Face and serves it on port 8080. SageMaker calls `/ping` (is it alive?) and forwards your requests to `/invocations`.

**5. Environment variables.** Settings handed to the container at start. In this container, `SM_VLLM_<NAME>` becomes the vLLM flag `--<name>`; for example `SM_VLLM_MAX_MODEL_LEN=8192` becomes `--max-model-len 8192` ([docs](https://aws.github.io/deep-learning-containers/vllm/configuration/)).

**6. KV cache and context length.** The longer the maximum text length you allow (`max-model-len`), the more GPU memory vLLM reserves. We set 8192 so the model fits on a 24 GB card. Example: one chest X-ray image costs about 256 tokens (per the MedGemma card, 896x896 image = 256 tokens), a question maybe 30, an answer up to 300. That is far below 8192.

**7. The CUDA / AMI catch.** The container we need is built for **CUDA 13**. SageMaker's default machine image on g6/g6e has an older NVIDIA driver (CUDA 12.2). The endpoint needs the newer machine image `al2023-ami-sagemaker-inference-gpu-4-1` (driver 580, CUDA 13.0). Set via `InferenceAmiVersion` on the endpoint configuration ([AWS docs](https://docs.aws.eu/sagemaker/latest/dg/inference-gpu-drivers.html)). AWS documents it only for the API; whether the console shows it is **unverified**. That is why Step 4 may use CloudShell.

---

## Part 2. Hugging Face: terms and token (you do this yourself)

**Never paste the token into chat, a repo, a screenshot or a note.**

### Step 2.1 Accept the model terms
1. Open <https://huggingface.co/google/medgemma-2-E4B-it> while logged in.
2. Click the button that accepts the Health AI Developer Foundations terms. (Why: the model is *gated*; without this, downloads fail with 401/403.)
3. Reload the page. If you can see the "Files and versions" tab, you have access.

### Step 2.2 Create a dedicated token
Your existing `llm-api-token` is for another project. A separate token means you can revoke this one without breaking that one.
1. <https://huggingface.co/settings/tokens> > **+ Create new token**.
2. Type **Fine-grained**. Name: `sagemaker-medgemma2`.
3. Permissions: under *Repositories* tick **Read access to contents of all public gated repos you can access** (wording may differ slightly; you want read-only, nothing that writes). Create.
4. Copy it once into your password manager. You will paste it into the SageMaker console in Step 3.

### Why this is a risk, and the mitigation
The environment variable is stored as **plain text** in the Model. Anyone allowed to run `DescribeModel` can read it, and it appears in screenshots of that page. So: read-only token, do not screenshot Step 3, and **revoke the token at cleanup (Part 7)**. A safer alternative that keeps the token off AWS entirely: download the weights on your laptop, upload them to your own S3 bucket and point the Model at that S3 path (the container auto-detects `/opt/ml/model`). More steps; a good later improvement.

---

## Part 3. Create the Model (console, no cost yet)

Console > **Amazon SageMaker AI** > left menu **Deployments & inference** > **Deployable models** > **Create model**.

| Field | Value | Why |
|---|---|---|
| Model name | `medgemma2-e4b-model` | Identifies it later |
| IAM role | `SageMakerLearningRole` | Lets SageMaker pull the image and write logs |
| Container input | *Provide model artifacts and inference image location* | We bring our own image |
| Inference image | `763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-vllm:0.28.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04` | Matches the model card's transformers 5.15.0. From the [Hugging Face DLC list](https://huggingface.co/docs/sagemaker/en/dlcs/available). Whether this build serves Gemma 4 is **unverified**. |
| Model artifacts (S3) | leave empty | vLLM downloads from Hugging Face |
| Network isolation | **off** | On = the container cannot reach Hugging Face |
| Tag | `project` = `sagemaker-learning` | Cost filtering |

**Environment variables** (add each as key/value):

| Key | Value | What it does |
|---|---|---|
| `SM_VLLM_MODEL` | `google/medgemma-2-E4B-it` | Which model to download and serve |
| `HF_TOKEN` | *(your new token)* | Proves you accepted the terms |
| `SM_VLLM_DTYPE` | `bfloat16` | Native precision, uses ~16 GB |
| `SM_VLLM_MAX_MODEL_LEN` | `8192` | Caps KV-cache memory so it fits 24 GB |
| `SM_VLLM_LIMIT_MM_PER_PROMPT` | `{"image": 2, "audio": 0}` | At most 2 images, and skip reserving audio memory. The flag exists in vLLM's [Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html); whether the `SM_VLLM_` prefix accepts JSON is **unverified**. If the endpoint fails to start on this line in the logs, delete this variable and retry. |

Click **Create model**. Nothing is billing yet. **Do not screenshot this page.**

---

## Part 4. Create the Endpoint configuration

### Option A: in the console
Deployments & inference > **Endpoint configurations** > **Create**.
- Name `medgemma2-e4b-config`, type *Provisioned*.
- One variant: model `medgemma2-e4b-model`, instance type **`ml.g6.xlarge`** (the form may pre-select a different one; check it, it decides the bill), count 1.
- Look in the variant's advanced settings for **model data download timeout** and **container startup health check timeout** and set both to **900** seconds. Why: the container downloads about 16 GB and loads it before it answers `/ping`; the default may declare failure too early (setting names in the console **unverified**).
- Look for an **inference AMI version** option. If you find it, choose `al2023-ami-sagemaker-inference-gpu-4-1`. If there is no such option, use Option B.

### Option B: CloudShell (if the console has no AMI option)
Open CloudShell (icon at the bottom-left of the console, or top bar). Make sure the region shows **N. Virginia**. Paste:

```bash
aws sagemaker create-endpoint-config --region us-east-1 \
  --endpoint-config-name medgemma2-e4b-config \
  --production-variants '[{
    "VariantName": "AllTraffic",
    "ModelName": "medgemma2-e4b-model",
    "InstanceType": "ml.g6.xlarge",
    "InitialInstanceCount": 1,
    "InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",
    "ModelDataDownloadTimeoutInSeconds": 900,
    "ContainerStartupHealthCheckTimeoutInSeconds": 900
  }]' \
  --tags Key=project,Value=sagemaker-learning
```

Expected output: a JSON block with an `EndpointConfigArn`. Check it:

```bash
aws sagemaker describe-endpoint-config --region us-east-1 \
  --endpoint-config-name medgemma2-e4b-config \
  --query 'ProductionVariants[0].[InstanceType,InferenceAmiVersion]'
```

You should see `["ml.g6.xlarge", "al2023-ami-sagemaker-inference-gpu-4-1"]`. Nothing is billing yet.

---

## Part 5. Create the Endpoint (billing starts here)

**Before you click: you are about to start `ml.g6.xlarge` at $1.1267/hour, expected to run about 1.5 hours (about $1.70). You must delete it in Part 7.**

Deployments & inference > **Endpoints** > **Create endpoint**.
- Choose **Single model (SME)**, not Inference component.
- *Use an existing endpoint configuration* > `medgemma2-e4b-config`.
- Name `medgemma2-e4b-endpoint`, tag `project=sagemaker-learning`. Create.

Status shows **Creating**. Expect **10 to 20 minutes** (pull a big container, download ~16 GB, load into GPU). Watch progress: Endpoint page > **View logs** (CloudWatch group `/aws/sagemaker/Endpoints/medgemma2-e4b-endpoint`).

**Healthy log lines look like this** (wording will vary):
```
Loading model weights ...
Model loading took 15.x GiB
Application startup complete.
```
Then status flips to **InService**.

**Troubleshooting table**

| What you see | Likely cause | Fix |
|---|---|---|
| Create fails at once with `ResourceLimitExceeded` | quota used up | You have 1 for g6.xlarge; delete any other g6.xlarge endpoint |
| Create fails with a plan/permission/account message | Free plan may block GPU (unverified) | Send me the exact text; do not retry in a loop |
| Logs: 401 / 403 / "gated repo" | terms not accepted, or token lacks access | Redo 2.1; create a new token; recreate the Model |
| Logs: `CUDA out of memory` or "not enough KV cache" | 24 GB too tight | Lower `SM_VLLM_MAX_MODEL_LEN` to 4096, or switch to `ml.g6e.xlarge` (delete endpoint + config, recreate config) |
| Logs: NVIDIA driver / CUDA version error | AMI setting missing | Use Option B and confirm `InferenceAmiVersion` |
| Logs: model architecture not supported / unknown | vLLM build too old for Gemma 4 | Copy the log line to me; we pick another image |
| Logs: error about `limit-mm-per-prompt` | JSON env var not accepted | Remove that variable |
| Stuck on Creating more than ~30 min | startup timeout too short or hang | Check logs; delete the endpoint to stop billing |

**If creation fails, delete the failed endpoint anyway** so nothing lingers.

---

## Part 6. Test the endpoint

Use CloudShell (already authenticated). Start with a **text-only** test so a failure tells you something specific: if text works but images fail, the endpoint is healthy and only the image format is wrong.

### 6.1 Text test
```bash
cat > payload.json <<'JSON'
{
  "model": "google/medgemma-2-E4B-it",
  "max_tokens": 300,
  "temperature": 1.0,
  "top_p": 0.95,
  "messages": [
    {"role": "user", "content": "In plain language, what is hypertension and why does it matter?"}
  ]
}
JSON

aws sagemaker-runtime invoke-endpoint --region us-east-1 \
  --endpoint-name medgemma2-e4b-endpoint \
  --content-type application/json \
  --body fileb://payload.json out.json

cat out.json
```
Line by line: `payload.json` is the request in OpenAI-style chat format (the format the DLC docs show). `temperature 1.0` and `top_p 0.95` are the values the model card recommends. `fileb://` sends the file as raw bytes. The answer is written to `out.json`.

**Expected shape** (illustrative, not real output):
```json
{"choices":[{"message":{"role":"assistant","content":"Hypertension means high blood pressure ..."}}], ...}
```
Read just the answer text: `python3 -c "import json;print(json.load(open('out.json'))['choices'][0]['message']['content'])"`

### 6.2 Image test (format **unverified** on SageMaker)
Use a public-domain or synthetic image, never a real patient scan. Encode it as base64 so the endpoint does not need internet access:

```bash
IMG=$(base64 -w0 xray.png)        # xray.png = your synthetic/public image, uploaded via CloudShell Actions > Upload file
cat > payload_img.json <<JSON
{
  "model": "google/medgemma-2-E4B-it",
  "max_tokens": 300,
  "messages": [
    {"role": "user", "content": [
      {"type": "text", "text": "Describe this chest X-ray in plain language. This is for education only."},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,${IMG}"}}
    ]}
  ]
}
JSON
aws sagemaker-runtime invoke-endpoint --region us-east-1 \
  --endpoint-name medgemma2-e4b-endpoint \
  --content-type application/json \
  --body fileb://payload_img.json out_img.json
cat out_img.json
```
Keep the image small (under about 1 MB) so the request stays inside SageMaker's payload limit.

### 6.3 From your laptop
Same commands in PowerShell/CMD with `--profile cdk-deployer` added if it is not your default profile (you chose that profile in milestone 1).

### 6.4 What to try, for learning
- Ask the same question with and without a system message such as "You are a patient-education assistant. Do not give diagnoses."
- Ask the model to describe an image, then to list uncertainties. Note where it hedges.
- Change `max_tokens` from 100 to 600 and watch response time change.

### 6.5 Hand the app change to your Claude Code (spec, no code here)
Ask it to update the Gradio app so it: (a) sends the chat-messages JSON above; (b) has an image upload converted to a base64 data URI; (c) reads `choices[0].message.content`; (d) takes endpoint name and region from config; (e) shows the medical disclaimer in the UI; (f) uses temperature 1.0 and top_p 0.95; (g) has a clear error message if the endpoint is not InService. Save the spec as `docs/specs/medgemma-app-spec.md`.

---

## Part 7. Clean up (same hour, do not skip)

1. Endpoints > `medgemma2-e4b-endpoint` > **Delete**. (This stops the billing.)
2. Endpoint configurations > `medgemma2-e4b-config` > **Delete**.
3. Deployable models > `medgemma2-e4b-model` > **Delete**.
4. Hugging Face > Settings > Access Tokens > `sagemaker-medgemma2` > **Revoke**.
5. Verify: Endpoints list is empty. Next day check Billing > Cost Explorer (filter service SageMaker) for no new GPU charges.
6. CloudWatch log group `/aws/sagemaker/Endpoints/medgemma2-e4b-endpoint` stays and costs pennies; delete it if you like.

**Forgotten endpoint costs:** about $27/day on g6.xlarge, $63/day on g6e.xlarge.

---

## Part 8. Portfolio and write-up
Screenshots worth taking, with account ID and token hidden: the quota rows (crop the header), InService endpoint showing instance type, a CloudWatch log line "model loading took ... GiB", the text answer, the image answer, and the empty Endpoints list after cleanup. In the write-up explain: why 4B-effective still needed a 24 GB GPU (Part 1), why bf16, why CUDA 13 forced the AMI setting, and how you would harden token handling (S3 route).

## Part 9. Checklist
- [x] Quotas: g6.xlarge = 1, g6e.xlarge = 1, g5.xlarge = 2
- [ ] Accepted terms on `google/medgemma-2-E4B-it`
- [ ] New read-only token `sagemaker-medgemma2` (kept private)
- [ ] Model `medgemma2-e4b-model` created and tagged
- [ ] Endpoint config created with `InferenceAmiVersion` (console or CloudShell)
- [ ] Endpoint InService (note the time it took)
- [ ] Text test passed; image test passed
- [ ] **Deleted endpoint, config, model; revoked token**
- [ ] Next: milestone 3 (training job)

## Sources
[Model card](https://huggingface.co/google/medgemma-2-E4B-it) | [MedGemma 2 docs](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card) | [vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html) | [HF DLC images](https://huggingface.co/docs/sagemaker/en/dlcs/available) | [DLC vLLM on SageMaker](https://aws.github.io/deep-learning-containers/vllm/deployment/sagemaker/) | [SageMaker GPU drivers / AMI](https://docs.aws.eu/sagemaker/latest/dg/inference-gpu-drivers.html) | [SageMaker pricing](https://aws.amazon.com/sagemaker-ai/pricing/)

---

## Part 10. What actually happened, and the recipe that worked (16 Dec 2026)

MedGemma 2 E4B was deployed on a SageMaker GPU real-time endpoint, tested, and deleted. The first guide had several wrong guesses; this is the corrected record.

**Working recipe**
- Model `google/medgemma-2-E4B-it`, container `huggingface-vllm:0.28.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04` (us-east-1, DLC account).
- Endpoint configuration created from the **CLI/CloudShell**, because the console form has no inference AMI field. It needs `InferenceAmiVersion = al2023-ami-sagemaker-inference-gpu-4-1` (CUDA 13 image).
- Instance `ml.g5.xlarge` ($1.408/hour). 24 GB is enough: weights took 14.61 GiB and vLLM had 5.03 GiB left for KV cache (94,096 tokens) at `max-model-len` 8192.
- Model environment variables: `SM_VLLM_MODEL`, `HF_TOKEN`, `SM_VLLM_DTYPE=bfloat16`, `SM_VLLM_MAX_MODEL_LEN=8192`, `SM_VLLM_LIMIT_MM_PER_PROMPT={"image": 2, "audio": 0}`, plus the two that fixed the crash: **`VLLM_USE_V2_MODEL_RUNNER=0`** and **`SM_VLLM_KV_TRANSFER_CONFIG=false`**.
- Without those two, the container crashed on every start with `KeyError: 'language_model.model.layers.24.self_attn.attn'` (cause not fully confirmed: this image enabled an LMCache KV connector and the V2 model runner, which seem not to handle Gemma 4's shared-KV layers). Which of the two variables mattered was not isolated.

**Problems met and lessons**
1. **No GPU capacity.** `ml.g6.xlarge` failed with `InsufficientInstanceCapacity` after about 30 minutes (no machine, so no compute charge expected). Capacity is not checkable beforehand. SageMaker's `InstancePools` (priority list of instance types, CLI only here) helped, but **every type in the pool must have free quota**, or CreateEndpoint is refused.
2. **A Creating endpoint cannot be deleted**; it must reach InService or Failed first. A failed attempt can therefore cost 20 to 30 minutes of waiting.
3. **Token handling.** Put the token in a hidden `read -s -p "label" VAR` prompt, never inside the quotes. Pasting a multi-line block into a `read` prompt makes `read` swallow later lines (the stored token was 996 characters). Always check the length (about 37 for a Hugging Face token) before creating the model. The token was also exposed in chat once; revoke it at the end of the project.
4. **Forgotten endpoint.** The v3 endpoint ran about 4.5 hours before testing (roughly $6 on g5). Test first, then delete in the same sitting.
5. The console has no way to check capacity in advance; the "Resource availability" link on the endpoint page was not explored.

**Cleanup checklist for this milestone**
- Endpoints: v2 and v3 deleted (v3 confirmed deleted by the user; v2 showed Deleting).
- Still to delete if present: endpoint configs `medgemma2-e4b-config`, `-config-g5`, `-config-pools`, `-config-v2`, `-config-v3`, `-config-v3-g5`; models `medgemma2-e4b-model`, `-model-v2`, `-model-v3`.
- Revoke the Hugging Face token.
- Check Cost Explorer (service SageMaker) for the total of this milestone.
