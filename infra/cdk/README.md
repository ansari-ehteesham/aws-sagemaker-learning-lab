# Qwen endpoint with AWS CDK (Python)

Recreates the [milestone 1](../../docs/milestone1-deploy-qwen-on-sagemaker.md) CPU endpoint (`Qwen/Qwen2.5-0.5B-Instruct`) as code: `cdk deploy` creates it, `cdk destroy` removes it. New to CDK? Read [the concepts guide](../../docs/cdk-concepts-guide.md) first. Spec: [cdk-qwen-endpoint-spec.md](../../docs/specs/cdk-qwen-endpoint-spec.md).

## What it creates
| Resource | Name | Purpose |
|---|---|---|
| IAM role | generated | Lets SageMaker pull the container image and write logs (least privilege) |
| SageMaker Model | `qwen25-05b-chat` | WHAT to run: HF container + `HF_MODEL_ID`, `HF_TASK` |
| Endpoint config | `qwen25-05b-config` | WHERE/HOW BIG: `ml.m5.xlarge` x 1 |
| Endpoint | `qwen25-05b-endpoint` | The running service. **Bills per hour while it exists** |

Everything is tagged `project=sagemaker-learning`. Region is pinned to `us-east-1`.

## Versions
- `aws-cdk-lib` >= 2.279 (tested with 2.279.0), `constructs` >= 10.0 (tested with 10.8.1), Python >= 3.10, `pytest` >= 8. Exact versions: `uv.lock`.
- AWS CDK CLI (Node.js, `npm install -g aws-cdk`): tested with 2.1145.0 on Node 22. The CLI must be at least as new as the library.

## Settings (CDK context, no secrets)
| Context key | Default | Example |
|---|---|---|
| `instance_type` | `ml.m5.xlarge` | `cdk deploy -c instance_type=ml.m5.large` |
| `role_arn` | none (stack creates a role) | `cdk deploy -c role_arn=<ARN of SageMakerLearningRole>` |
| `use_full_access_policy` | `false` | `cdk deploy -c use_full_access_policy=true` (fallback if the narrow role cannot start the endpoint) |

The narrow role was tested on 16 Dec 2026: the endpoint reached InService and answered requests, so the fallback was not needed. If a future change breaks start-up, check the log group `/aws/sagemaker/Endpoints/qwen25-05b-endpoint`, then retry with the fallback above.

## Runbook (PowerShell)
Select your AWS profile once per session (any profile allowed to use CloudFormation, IAM and SageMaker; this repo was tested with `default`): `$env:AWS_PROFILE = "default"`. The stack takes the account from that profile, so no account ID is stored in code.

Never print or commit keys, and do not paste `sts get-caller-identity` output anywhere in the repo.

### 0. Prerequisites
```powershell
node --version; npm --version; uv --version; aws --version
npm install -g aws-cdk
cdk --version
aws sts get-caller-identity
```

### 1. Bootstrap (once per account and region; skip if `CDKToolkit` already exists)
```powershell
aws cloudformation describe-stacks --stack-name CDKToolkit --region us-east-1
```
If it says the stack does not exist:
```powershell
cdk bootstrap aws://<YOUR_ACCOUNT_ID>/us-east-1
```
It creates a `CDKToolkit` stack with a staging S3 bucket, an ECR repo and IAM roles. They cost almost nothing, are shared by all later CDK stacks, and **stay after `cdk destroy` by design**.

### 2. Check offline (free)
```powershell
cd infra\cdk
uv sync
uv run pytest
cdk synth
cdk diff
```

### 3. Cost gate (read before deploying)
- Instance: `ml.m5.xlarge`, 1 instance, us-east-1, Real-Time Inference, On-Demand.
- Hourly price: **not verified yet.** Check https://aws.amazon.com/sagemaker-ai/pricing/ and write the number and date here before the first deploy: `$____/h (checked ____)`. The only figure seen so far was about $0.23/h, from a training example, so treat it as an estimate.
- Time: about 5 to 10 minutes to reach InService plus your testing, so well under 1 hour.
- Billing starts when the endpoint is created and stops when it is deleted.

### 4. Deploy
```powershell
cdk deploy
```

### 5. Test
```powershell
Set-Content -Path payload.json -Encoding ascii -Value '{"inputs":"What is Amazon SageMaker?","parameters":{"max_new_tokens":100}}'
aws sagemaker-runtime invoke-endpoint --region us-east-1 --endpoint-name qwen25-05b-endpoint --content-type application/json --body fileb://payload.json out.json
Get-Content out.json
```
Or the chat app: `cd ..\..\apps\chat; uv run chat_app.py`. Do not commit `payload.json` or `out.json` (both are in `.gitignore`).

### 6. Destroy and verify (always)
```powershell
cdk destroy
aws sagemaker list-endpoints --region us-east-1
aws sagemaker list-endpoint-configs --region us-east-1
aws sagemaker list-models --region us-east-1
aws cloudformation describe-stacks --stack-name QwenEndpointStack --region us-east-1
```
The three lists must show no `qwen25-05b-*` entries, and the last command should say the stack does not exist. If `cdk destroy` fails, delete by hand in this order: endpoint, endpoint config, model.

## Design notes
- **L1 constructs** (`CfnModel`, `CfnEndpointConfig`, `CfnEndpoint`) match the three console objects one to one. An L2 exists only in the experimental `aws-cdk.aws-sagemaker-alpha` package; a possible later step.
- **Fixed names** keep parity with milestone 1 and the chat app. The cost: CloudFormation cannot replace a fixed-name resource in place, so changing a name or instance type later may need `cdk destroy` then `cdk deploy`.
- **Role in the stack** so anyone can clone and deploy, and `destroy` leaves nothing behind. The model explicitly depends on the role's policy so permissions exist before SageMaker starts the container.
- **Network isolation is off** because the container downloads the model from the Hugging Face Hub at start-up.
- `cdk synth` prints a note about unconfigured feature flags. It is informational and harmless here.

## Layout
```
app.py                       entry point, tags, context settings
qwen_endpoint/qwen_stack.py  the stack
tests/test_qwen_stack.py     offline tests (uv run pytest)
cdk.json                     tells the CDK CLI how to run the app
```
