# MedGemma 2 (E4B) GPU endpoint with AWS CDK (Python)

Recreates the console-built MedGemma 2 endpoint as code: `cdk deploy` creates it, `cdk destroy` removes it. It is a separate project from the [Qwen CDK stack](../cdk/README.md) and shares nothing with it. New to CDK? Read [the concepts guide](../../docs/cdk-concepts-guide.md) first. The spec this was built from is `docs/specs/cdk-medgemma2-gpu-endpoint-spec.md`.

> **For education only.** MedGemma is a research model, "not intended to directly inform clinical diagnosis". Use synthetic or public images only, never patient data.

## What it creates
| Resource | Name | Purpose |
|---|---|---|
| IAM role | generated | Lets SageMaker pull the container image and write logs (least privilege) |
| SageMaker Model | `medgemma2-cdk-model` | WHAT to run: Hugging Face vLLM GPU container + settings |
| Endpoint config | `medgemma2-cdk-config` | WHERE/HOW BIG: `ml.g5.xlarge` x 1, CUDA 13 driver image, 15-minute timeouts |
| Endpoint | `medgemma2-cdk-endpoint` | The running service. **Bills per hour while it exists** |

Stack ID `MedGemma2GpuEndpointStack`. Everything is tagged `project=sagemaker-learning`. Region is pinned to `us-east-1`. All names start with `medgemma2-cdk-`, so they never clash with the console-made `medgemma2-e4b-*` resources or the Qwen stack.

## Versions
- `aws-cdk-lib` >= 2.279 (tested with 2.279.0), `constructs` >= 10.0 (tested with 10.8.1), Python >= 3.10, `pytest` >= 8 (tested with 9.2.0), `boto3` >= 1.35 (tested with 1.45.1, only for `scripts/invoke_text.py`). Exact versions: `uv.lock`.
- AWS CDK CLI (Node.js, `npm install -g aws-cdk`): tested with 2.1145.0 on Node 22. The CLI must be at least as new as the library.
- The SageMaker Python SDK is **not** used here: CloudFormation does the create.
- All the endpoint-config properties the stack needs (`inference_ami_version`, the two timeouts, `instance_pools`, `variant_instance_provision_timeout_in_seconds`) exist as real properties in 2.279.0, so no escape hatch is used. If a future library version drops `inference_ami_version`, the fallback is `endpoint_config.add_property_override("ProductionVariants.0.InferenceAmiVersion", "al2023-ami-sagemaker-inference-gpu-4-1")`.

## Fixed settings and why
| Setting | Value | Why |
|---|---|---|
| Image | `huggingface-vllm:0.28.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04` (AWS DLC registry) | The account ID in the URI is AWS's public registry, not yours |
| `InferenceAmiVersion` | `al2023-ami-sagemaker-inference-gpu-4-1` | The image is built for CUDA 13; the default GPU image is older |
| Start-up and download timeouts | 900 s each | About 15 GB of weights download at start |
| Network isolation | off | The container must reach Hugging Face |
| `SM_VLLM_MAX_MODEL_LEN` | `8192` | Caps KV-cache memory so it fits 24 GB |
| `SM_VLLM_LIMIT_MM_PER_PROMPT` | `{"image": 2, "audio": 0}` | At most 2 images, no audio memory |
| `VLLM_USE_V2_MODEL_RUNNER` | `0` | Crash fix: without it vLLM 0.28 died with a `KeyError` building the KV cache |
| `SM_VLLM_KV_TRANSFER_CONFIG` | `false` | Crash fix for the same error. The image auto-enables an LMCache connector that clashes with the Gemma 4 layers (cause not fully verified, the fix is) |

`volume_size_in_gb` is deliberately not set: the default g5.xlarge storage held the weights. It is the knob to turn if a bigger model runs out of disk.

## Settings (CDK context, no secrets)
| Context key | Default | Example |
|---|---|---|
| `instance_type` | `ml.g5.xlarge` (allowed: `ml.g5.xlarge`, `ml.g6.xlarge`, `ml.g6e.xlarge`) | `cdk deploy -c instance_type=ml.g6.xlarge` |
| `max_model_len` | `8192` | `cdk deploy -c max_model_len=4096` |
| `hf_secret_name` | `sagemaker-learning/hf-token` | `cdk deploy -c hf_secret_name=my/secret` |
| `hf_token_from_env` | `false` | `cdk deploy -c hf_token_from_env=true` (last resort, see "The token") |
| `fallback_instance_types` | none (stretch, see below) | `cdk deploy -c fallback_instance_types=ml.g5.xlarge,ml.g6.xlarge` |
| `role_arn` | none (stack creates a role) | `cdk deploy -c role_arn=<ARN of SageMakerLearningRole>` |
| `use_full_access_policy` | `false` | `cdk deploy -c use_full_access_policy=true` (fallback if the narrow role cannot start the endpoint) |

A typo in `instance_type` fails at `cdk synth` with a clear message, not 20 minutes into a deploy.

The narrow IAM role has **not been tested on this stack yet** (it worked for the Qwen stack). If the endpoint fails to start, read the log group `/aws/sagemaker/Endpoints/medgemma2-cdk-endpoint`, then retry with the full-access fallback.

### Fixed names mean "destroy, then deploy"
CloudFormation cannot replace a resource that has a fixed name. To change the instance type or `max_model_len` later, run `cdk destroy` and then `cdk deploy` again.

### Optional fallback pools (stretch, off by default)
`-c fallback_instance_types=ml.g5.xlarge,ml.g6.xlarge` builds `instance_pools` (priority 1, 2, ...) and leaves out `instance_type`, because the API accepts one or the other. It also sets a 1200 s provisioning timeout. Use it either/or with `instance_type`; giving both is refused.

Catch seen on 16 Dec 2026: SageMaker checks the quota of **every** type in the list, so a type whose quota is already used (g6 and g6e were 1 each) makes the whole create fail with `ResourceLimitExceeded`. This path has only been synthesized, not deployed.

## The token (read this)
The model is gated, so the container needs a Hugging Face token. **The token never goes into this repo, a file, or a chat.**

- **Default route, Secrets Manager.** You create a secret once, by hand (step 1). The stack never creates it, so `cdk destroy` does not delete it. The stack emits a CloudFormation dynamic reference (`{{resolve:secretsmanager:sagemaker-learning/hf-token:SecretString:::}}`) and CloudFormation looks the value up at deploy time. The token is therefore **not** in the synthesized template, `cdk.out/` or git. The execution role needs no access to the secret.
- **Last resort, `-c hf_token_from_env=true`.** Copies `$env:HF_TOKEN` into the template. That writes the token into `cdk.out/` (which must stay git-ignored; it is). It is never used unless you ask: a token that merely sits in your shell is ignored. With the flag set and no `HF_TOKEN`, synth fails with a clear error.
- **Honest trade-off.** Either way, SageMaker stores the value as a plain container environment variable on the Model. Anyone with `sagemaker:DescribeModel` (and the console model page) can read it. A secret store keeps it out of git and out of the template, not out of the model. Hardening options: use a read-only token and **revoke it when the learning phase ends**, or download the weights to S3 once and serve them with `model_data_source` and no token (a later milestone).
- **Unverified until a real deploy:** that CloudFormation accepts the dynamic reference inside `Environment` of `AWS::SageMaker::Model`. `cdk synth` and the tests only prove the reference is emitted. If the deploy rejects it, use `hf_token_from_env` and say so in the write-up.

## Runbook (PowerShell)
Select your AWS profile once per session (any profile allowed to use CloudFormation, IAM, SageMaker and Secrets Manager; this repo was tested with `default`): `$env:AWS_PROFILE = "default"`. The stack takes the account from that profile, so no account ID is stored in code. (The spec mentions a `cdk-deployer` profile; it does not exist on this machine, so the commands below use the active profile instead of `--profile`.)

Never print or commit keys, and do not paste `sts get-caller-identity` output anywhere in the repo.

### 0. Before you start: free the quota and avoid double billing
The console-made endpoint `medgemma2-e4b-v3-endpoint` bills (about $1.41 per hour, see step 3) until it is deleted. The g5 quota is 2, so a second g5 endpoint would deploy, but **both would bill**. Delete the old one first (see "Console leftovers").

### 1. One-time: the Hugging Face token secret
Do this yourself, outside any file or chat. Put the real token in place of the placeholder in a local text editor, not in a chat:
```powershell
aws secretsmanager create-secret --name sagemaker-learning/hf-token --secret-string "PASTE_TOKEN_HERE" --region us-east-1 --tags Key=project,Value=sagemaker-learning
```
Secrets Manager charges per secret per month. The current price is unverified here: check https://aws.amazon.com/secrets-manager/pricing/. Delete the secret at the end of the learning phase and revoke the token on huggingface.co.

### 2. Build and check offline (free)
```powershell
cd infra\cdk-medgemma2
uv sync
uv run pytest
cdk synth
cdk diff
```
`cdk synth` and `uv run pytest` need no AWS access. `cdk diff` reads your account (and uploads the template to the CDK staging bucket) but deploys nothing. Bootstrap is already done for the account if the Qwen stack deployed; check with `aws cloudformation describe-stacks --stack-name CDKToolkit --region us-east-1`.

### 3. Cost gate (read before deploying)
- Instance `ml.g5.xlarge`, 1 instance, us-east-1.
- Price: **$1.408 per hour, observed on the 16 Dec 2026 console endpoint. Not verified on the AWS pricing page**: https://aws.amazon.com/sagemaker-ai/pricing/ did not show per-hour rates for these instances in its static text (the tables seem to load with JavaScript), so check the AWS Pricing Calculator before relying on it. Same observation for the alternatives: `ml.g6.xlarge` $1.1267 per hour, `ml.g6e.xlarge` $2.6054 per hour.
- Expected time to InService: about 15 to 30 minutes (provisioning, 15 GB download, load). Billing starts when the machine is assigned, so a failed or slow start can still bill.
- Plan the test to take under an hour: about $1.5 or less.

### 4. Deploy
```powershell
cdk deploy
# optional: cdk deploy -c instance_type=ml.g6.xlarge
```
`cdk deploy` waits for InService and can take 20+ minutes (a CloudFormation timeout is possible). If it fails, read the log group `/aws/sagemaker/Endpoints/medgemma2-cdk-endpoint` in CloudWatch, then delete the failed stack with `cdk destroy`.

### 5. Test (text first)
```powershell
cd infra\cdk-medgemma2
uv run python scripts/invoke_text.py
```
It checks the endpoint is `InService`, asks a plain-language question about hypertension, and prints the answer, the elapsed seconds and an education-only disclaimer. Settings come from `ENDPOINT_NAME` (default `medgemma2-cdk-endpoint`), `AWS_REGION` (default `us-east-1`) and `AWS_PROFILE`.

For the chat UI, use `apps/chat` unchanged, with environment variables:
```powershell
cd apps\chat
$env:ENDPOINT_NAME = "medgemma2-cdk-endpoint"
uv run --env-file medgemma.env.example chat_app.py
```
Checked with uv 0.8.3: a variable already set in the shell **wins** over the same name in the env file, so `ENDPOINT_NAME` above overrides the file's `medgemma2-e4b-v3-endpoint`. Try images only after text works.

### 6. DESTROY and verify (always, right after testing)
```powershell
cdk destroy
aws sagemaker list-endpoints --region us-east-1
aws sagemaker list-endpoint-configs --region us-east-1
aws sagemaker list-models --region us-east-1
aws cloudformation describe-stacks --stack-name MedGemma2GpuEndpointStack --region us-east-1
```
There should be no `medgemma2-cdk-*` entries and the last command should say the stack does not exist. The Secrets Manager secret stays on purpose: delete it by hand when you are finished, and revoke the token.

### Console leftovers (you delete these; this stack does not touch them)
Still on the account from the manual build: endpoint `medgemma2-e4b-v3-endpoint` (billing); configs `medgemma2-e4b-config`, `-config-g5`, `-config-pools`, `-config-v2`, `-config-v3`, `-config-v3-g5`; models `medgemma2-e4b-model`, `-model-v2`, `-model-v3`. Delete in this order: endpoint, then configs, then models. Verify with the three `list-*` commands above.

## Tests
`uv run pytest` (44 tests, offline) checks: one of each SageMaker resource and the `medgemma2-cdk-` names; instance type (default, override, typos refused); driver image and timeouts; exact image URI and environment values; fallback pools; the token routes (dynamic reference, no `hf_` token in the template, env route only when asked, fail-fast errors); tags; the narrow role; and that no 12-digit account ID is hard-coded (AWS's public registry ID is the only exception).

## Files
```
app.py                          # App, tags, context parsing
cdk.json                        # "app": "uv run python app.py"
pyproject.toml, uv.lock         # uv-managed
medgemma2_endpoint/medgemma2_stack.py   # the stack, validation helpers, constants
tests/test_medgemma2_stack.py   # offline assertions
scripts/invoke_text.py          # text-only smoke test (boto3)
```
