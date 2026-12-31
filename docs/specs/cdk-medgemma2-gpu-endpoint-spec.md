# Spec: deploy MedGemma 2 (E4B) on a GPU endpoint with AWS CDK (Python)

Status: spec only. Claude Code writes the implementation.
Location: a NEW, separate project at `infra/cdk-medgemma2/`.
Background for the user: [../cdk-gpu-vs-cpu-notes.md](../cdk-gpu-vs-cpu-notes.md), [../cdk-concepts-guide.md](../cdk-concepts-guide.md), [../milestone2-medgemma2-step-by-step.md](../milestone2-medgemma2-step-by-step.md).

## RULE 0: do not touch the existing Qwen CDK project
The Qwen stack (`infra/cdk/`) works and is in the portfolio. This work must not change it.
- Create everything new under `infra/cdk-medgemma2/`. It has its own `app.py`, `cdk.json`, `pyproject.toml`, `uv.lock`, package, tests and README.
- Do NOT edit, move, rename, reformat, re-lock or delete anything in `infra/cdk/` (including `uv.lock`, `cdk.json`, `qwen_endpoint/`, `tests/`). Do not import from it. Copy ideas, not files.
- Do NOT edit `apps/chat/` either. Reuse it as a client only, by setting environment variables (see "Test").
- Separate stack ID (`MedGemma2GpuEndpointStack`) and separate resource names (all prefixed `medgemma2-cdk-`), so the two CloudFormation stacks never share or replace resources.
- Allowed edits outside the new folder: add new files under `docs/`; add one row to the milestone table in the root `README.md`; add lines to `.gitignore` only if `infra/cdk-medgemma2/cdk.out/` or `.venv/` is not already ignored.
- Before finishing, run `git status` and confirm that no path under `infra/cdk/` or `apps/chat/` is modified. Do not run git commit unless the user asks.

## Goal
One command (`cdk deploy`) creates a SageMaker real-time endpoint that serves `google/medgemma-2-E4B-it` on one GPU; one command (`cdk destroy`) removes it. It reproduces the console and CLI build that worked on 16 Dec 2026 (endpoint `medgemma2-e4b-v3-endpoint` on `ml.g5.xlarge`).

## Fixed facts (verified on the working endpoint)
| Item | Value |
|---|---|
| Region | `us-east-1` only |
| Default instance | `ml.g5.xlarge` (1x NVIDIA A10G, 24 GB). Worked. |
| Alternatives | `ml.g6.xlarge` (L4, 24 GB): hit `InsufficientInstanceCapacity` at times. `ml.g6e.xlarge` (L40S, 48 GB): roomier, dearer. |
| Image | `763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-vllm:0.28.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04` (AWS DLC registry; the account ID is AWS's, fine to commit) |
| Inference AMI | `InferenceAmiVersion = al2023-ami-sagemaker-inference-gpu-4-1` (driver 580, CUDA 13.0). Required: the image is built for CUDA 13 and the default AMI is older. |
| Timeouts | `ContainerStartupHealthCheckTimeoutInSeconds = 900`, `ModelDataDownloadTimeoutInSeconds = 900` (about 15 GB of weights download at start-up) |
| Network isolation | off (container must reach Hugging Face) |
| Tag | `project=sagemaker-learning` on everything |

### Container environment variables (all required unless noted)
| Variable | Value | Why |
|---|---|---|
| `SM_VLLM_MODEL` | `google/medgemma-2-E4B-it` | model to download and serve |
| `HF_TOKEN` | from Secrets Manager (see below) | the model is gated |
| `SM_VLLM_DTYPE` | `bfloat16` | native precision, about 16 GB of weights |
| `SM_VLLM_MAX_MODEL_LEN` | `8192` | caps KV-cache memory so it fits 24 GB |
| `SM_VLLM_LIMIT_MM_PER_PROMPT` | `{"image": 2, "audio": 0}` | at most 2 images, skip audio memory (JSON string) |
| `VLLM_USE_V2_MODEL_RUNNER` | `0` | **crash fix**: without it vLLM 0.28 died with a `KeyError` building the KV cache |
| `SM_VLLM_KV_TRANSFER_CONFIG` | `false` | **crash fix**, same error (the image auto-enables an LMCache connector that clashes with Gemma 4 layers; cause not fully verified, the fix is) |

Put these in a small dict constant with a comment per line. Make `max_model_len` overridable by context (`-c max_model_len=4096`), default 8192.

## Decisions and reasons
1. **Constructs:** L1 `CfnModel`, `CfnEndpointConfig`, `CfnEndpoint` from `aws_cdk.aws_sagemaker`, same as the Qwen stack, so the three objects match the console. I checked `aws-cdk-lib` 2.279.0 on 16 Dec 2026: `CfnEndpointConfig.ProductionVariantProperty` already has `inference_ami_version`, `model_data_download_timeout_in_seconds`, `container_startup_health_check_timeout_in_seconds`, `instance_pools`, `variant_instance_provision_timeout_in_seconds` and `volume_size_in_gb`. So **no escape hatch is needed**. If a future version lacks `inference_ami_version`, fall back to `endpoint_config.add_property_override("ProductionVariants.0.InferenceAmiVersion", "al2023-ami-sagemaker-inference-gpu-4-1")` and say so in the README.
2. **Instance type via context:** `cdk deploy -c instance_type=ml.g6.xlarge`. Default `ml.g5.xlarge`. Validate against an allow-list (`ml.g5.xlarge`, `ml.g6.xlarge`, `ml.g6e.xlarge`) and raise a clear error otherwise, so a typo does not become a 20-minute failed deploy.
3. **Optional fallback pools (stretch, off by default):** `-c fallback_instance_types=ml.g5.xlarge,ml.g6.xlarge` builds `instance_pools` (priority 1, 2, ...) and omits `instance_type` (the API accepts one or the other). Document the catch seen on 16 Dec: SageMaker checks the quota of every type in the list, so a type whose quota is already used (g6 and g6e are 1 each) makes the whole create fail with `ResourceLimitExceeded`. Also set `variant_instance_provision_timeout_in_seconds=1200` when pools are used.
4. **HF token: never in the repo, never in chat.**
   - Preferred: the user creates a Secrets Manager secret once, by hand (console or CLI, plain-text secret value, name `sagemaker-learning/hf-token`; the stack never creates it, so `cdk destroy` does not delete it and the token never touches code). The stack reads it with `SecretValue.secrets_manager(name).unsafe_unwrap()`, which emits a CloudFormation dynamic reference (`{{resolve:secretsmanager:...}}`). CloudFormation resolves it at deploy time, so the token is NOT in the synthesized template, `cdk.out/` or git. Secret name comes from context `hf_secret_name` (default above). The execution role does not need access to the secret, because CloudFormation resolves it, not the container.
   - Fallback: if `-c hf_secret_name` is not usable, read env var `HF_TOKEN` at synth time. Warn in the README that this writes the token into `cdk.out/` and the template; `cdk.out/` must stay git-ignored. Do not make this the default.
   - Fail fast with a readable error if neither is available.
   - **Trade-off to document (important, honest):** either way, SageMaker stores the value as a plain container environment variable on the Model. Anyone with `sagemaker:DescribeModel` (and the console model page) can read it. A secret manager keeps it out of git and out of the template, not out of the model. Hardening options for the write-up: a read-only HF token that is revoked after learning; or download weights to S3 once and use `model_data_source` with no token on the endpoint (later milestone). The README must tell the user to revoke the token when the learning phase ends.
   - Unverified, test with `cdk synth` and then a real deploy: that CloudFormation accepts the dynamic reference inside `Environment` of `AWS::SageMaker::Model`. If it does not, tell the user and use the env-var fallback.
5. **IAM role created in the stack** (public repo, `cdk destroy` cleans it up), trust `sagemaker.amazonaws.com`. Same narrow policy idea as the Qwen stack, but the ECR repo is `huggingface-vllm` (`arn:aws:ecr:us-east-1:763104351884:repository/huggingface-vllm`). Statements: `ecr:GetAuthorizationToken` on `*`; layer pull actions on that repo; CloudWatch Logs write on `/aws/sagemaker/*`; `cloudwatch:PutMetricData`. Context `use_full_access_policy=true` switches to `AmazonSageMakerFullAccess` as a fallback; `role_arn` context reuses an existing role. Add `model.node.add_dependency(role)` so the policy exists before the endpoint is created (same race the Qwen stack fixed).
6. **Names (explicit, no clash with console resources):** model `medgemma2-cdk-model`, config `medgemma2-cdk-config`, endpoint `medgemma2-cdk-endpoint`, stack `MedGemma2GpuEndpointStack`. Trade-off as in the Qwen spec: fixed names block in-place replacement, so changing the instance type later means `cdk destroy` then `cdk deploy`. Say it in the README.
7. **Outputs:** endpoint name, instance type, a ready-to-run invoke hint, and a one-line reminder `Delete when done: cdk destroy`. No account ID.
8. **Account and region:** `env=cdk.Environment(account=os.getenv("CDK_DEFAULT_ACCOUNT"), region="us-east-1")`. Profile `cdk-deployer`. No account ID anywhere in the repo (placeholder `<YOUR_ACCOUNT_ID>` in docs).
9. **Do not set** `volume_size_in_gb` (the g5.xlarge default storage held the 15 GB weights fine); mention it as a knob.

## Layout
```
infra/cdk-medgemma2/
  app.py                              # App, tags, one stack, context parsing and validation
  cdk.json                            # "app": "uv run python app.py"
  pyproject.toml, uv.lock             # uv-managed, own lock file
  medgemma2_endpoint/__init__.py
  medgemma2_endpoint/medgemma2_stack.py   # MedGemma2GpuEndpointStack
  tests/test_medgemma2_stack.py       # offline assertions
  scripts/invoke_text.py              # text-only smoke test (boto3)
  README.md                           # PowerShell runbook, versions, cost, cleanup
```
Add `docs/milestone2b-medgemma2-cdk.md` as a short learning write-up when the user has deployed it (leave the results to fill in; do not invent numbers).

## Versions (record in README and pyproject; uv.lock pins exact)
- `aws-cdk-lib>=2.279` (2.279.0 was the latest on PyPI on 16 Dec 2026 and exposes all properties above), `constructs>=10.0`, Python >= 3.10, `pytest>=8` and `boto3>=1.35` (dev/script group).
- CDK CLI (npm, `aws-cdk`) same family or newer than the library; record `cdk --version`.
- SageMaker Python SDK is NOT used by this stack (CloudFormation does the create). It is only needed in later notebooks.
- Read the live API docs for prop names: [CfnEndpointConfig](https://docs.aws.amazon.com/cdk/api/v2/python/aws_cdk.aws_sagemaker/CfnEndpointConfig.html), [CloudFormation ProductionVariant](https://docs.aws.amazon.com/AWSCloudFormation/latest/UserGuide/aws-properties-sagemaker-endpointconfig-productionvariant.html), [inference AMIs](https://docs.aws.amazon.com/sagemaker/latest/dg/inference-gpu-drivers.html), [HF vLLM DLC on SageMaker](https://aws.github.io/deep-learning-containers/vllm/deployment/sagemaker/).

## Tests (offline, `uv run pytest`)
Using `aws_cdk.assertions.Template.from_stack`:
- exactly one `AWS::SageMaker::Model`, `EndpointConfig`, `Endpoint`; names start with `medgemma2-cdk-`
- instance type `ml.g5.xlarge` by default; `ml.g6.xlarge` when context says so; an invalid type raises
- `InferenceAmiVersion` equals `al2023-ami-sagemaker-inference-gpu-4-1`; both timeouts 900
- image URI exact; the two fix env vars present with exact values; `EnableNetworkIsolation` false
- the template contains no literal `hf_` token and, for the Secrets Manager route, contains a `resolve:secretsmanager` reference (use a dummy secret name, never a real token); the env-var fallback test sets a dummy `hf_DUMMY` value only inside the test
- tag `project=sagemaker-learning` on the three resources and the role
- no hard-coded 12-digit account ID
`cdk synth` must succeed offline with a dummy secret name.

## Runbook (write into `infra/cdk-medgemma2/README.md`; PowerShell, profile `cdk-deployer`)
### 0. Before you start: free the quota and avoid double billing
The console-made `medgemma2-e4b-v3-endpoint` is still billing (about $1.41/h) until deleted. g5 quota is 2, so a second g5 endpoint would deploy, but both would bill. Delete the old one first (cleanup commands in "Console leftovers" below).

### 1. One-time: the Hugging Face token secret
The user does this themselves, outside any file or chat:
```powershell
aws secretsmanager create-secret --name sagemaker-learning/hf-token --secret-string "PASTE_TOKEN_HERE" --region us-east-1 --profile cdk-deployer --tags Key=project,Value=sagemaker-learning
```
Edit the placeholder locally in a text editor; do not paste it into chat. Cost: Secrets Manager charges per secret per month (verify the current price on https://aws.amazon.com/secrets-manager/pricing/; unverified here). Delete the secret at the end of the learning phase and revoke the token on huggingface.co. Claude Code must never ask for or handle the token.

### 2. Build and check offline (free)
```powershell
cd infra\cdk-medgemma2
uv sync
uv run pytest
cdk synth --profile cdk-deployer
cdk diff --profile cdk-deployer
```
Bootstrap is already done for the account if the Qwen stack deployed; check with `describe-stacks --stack-name CDKToolkit` as in the Qwen README.

### 3. COST GATE (state this to the user and wait for a yes)
- Instance `ml.g5.xlarge`, 1 instance, us-east-1. Price: **$1.408/h** as observed on the 16 Dec endpoint; verify on https://aws.amazon.com/sagemaker-ai/pricing/ and write the dated number in the README. g6.xlarge was $1.1267/h and g6e.xlarge $2.6054/h on 16 Dec.
- Expected time to InService: about 15 to 30 minutes (provisioning, 15 GB download, load). Billing starts when the machine is assigned, so a failed or slow start can still bill.
- Plan the test to take under an hour: about $1.5 or less.

### 4. Deploy
```powershell
cdk deploy --profile cdk-deployer
# optional: cdk deploy -c instance_type=ml.g6.xlarge --profile cdk-deployer
```
`cdk deploy` waits for InService (can take 20+ minutes; a CloudFormation timeout is possible). If it fails, read the log group `/aws/sagemaker/Endpoints/medgemma2-cdk-endpoint` and show the user the last log lines; delete the failed stack with `cdk destroy`.

### 5. Test (text only first)
`scripts/invoke_text.py`: boto3 `sagemaker-runtime` `invoke_endpoint`, `ContentType=application/json`, OpenAI chat body `{"model":"google/medgemma-2-E4B-it","max_tokens":300,"temperature":1.0,"top_p":0.95,"messages":[{"role":"user","content":"In plain language, what is hypertension and why does it matter? This is for education only."}]}`; print `choices[0].message.content` and the elapsed seconds. Take endpoint name from env `ENDPOINT_NAME` (default `medgemma2-cdk-endpoint`), region from `AWS_REGION` (default `us-east-1`), profile from `AWS_PROFILE`. Print a clear message if the endpoint is not InService. Include the education-only disclaimer in the output. The UI test: use `apps/chat` unchanged:
```powershell
cd apps\chat
$env:ENDPOINT_NAME="medgemma2-cdk-endpoint"; $env:AWS_PROFILE="cdk-deployer"
uv run --env-file medgemma.env.example chat_app.py
```
(Check that an explicitly set `ENDPOINT_NAME` wins over the env file; if not, tell the user instead of editing the app.) Images only after text works, synthetic or public images only, never patient data.

### 6. DESTROY and verify (always, right after testing)
```powershell
cdk destroy --profile cdk-deployer
aws sagemaker list-endpoints --region us-east-1 --profile cdk-deployer
aws sagemaker list-endpoint-configs --region us-east-1 --profile cdk-deployer
aws sagemaker list-models --region us-east-1 --profile cdk-deployer
aws cloudformation describe-stacks --stack-name MedGemma2GpuEndpointStack --region us-east-1 --profile cdk-deployer
```
No `medgemma2-cdk-*` entries and the stack should be gone. The Secrets Manager secret stays on purpose (delete it by hand when finished).

### Console leftovers (remind the user, do not delete for them)
Still on the account from the manual build: endpoint `medgemma2-e4b-v3-endpoint` (billing); configs `medgemma2-e4b-config`, `-config-g5`, `-config-pools`, `-config-v2`, `-config-v3`, `-config-v3-g5`; models `medgemma2-e4b-model`, `-model-v2`, `-model-v3`. Delete order: endpoint, then configs, then models. The v2 endpoint was already deleting. Verify with the three `list-*` commands.

## Acceptance
- `uv run pytest` and `cdk synth` pass with no AWS calls.
- `git status` shows nothing modified under `infra/cdk/` or `apps/chat/`.
- README states versions, dated price, the token trade-off, and the destroy-and-verify block.
- No token, key, account ID, `cdk.out/`, `.venv/`, `payload*.json` or `out*.json` committed.
- If real behavior differs from this spec (property names, dynamic reference, env vars), tell the user and note it in the docs; do not guess.

## End-of-session checklist (give to the user)
What was built; what is deployed (the stack exists only between deploy and destroy); what is still running (the console v3 endpoint until deleted; the Secrets Manager secret by design); next step (cleanup, then milestone 3, a training job).
