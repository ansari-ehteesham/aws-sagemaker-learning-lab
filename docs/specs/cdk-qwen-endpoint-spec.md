# Spec: deploy the Qwen endpoint with AWS CDK (Python)

Status: spec only. Claude Code writes the implementation. Location: `infra/cdk/`.
Concepts guide for the user: [../cdk-concepts-guide.md](../cdk-concepts-guide.md).

## Goal
Recreate the milestone 1 CPU endpoint (`Qwen/Qwen2.5-0.5B-Instruct`) as infrastructure as code, so one command creates it (`cdk deploy`) and one command removes it (`cdk destroy`). Same result as the console build in [milestone 1](../milestone1-deploy-qwen-on-sagemaker.md), but repeatable and reviewable in a public repo. Reuse `apps/chat/` to test it.

## Fixed facts (from milestone 1)
| Item | Value |
|---|---|
| Region | `us-east-1` |
| Instance | `ml.m5.xlarge`, 1 instance (endpoint quota 30) |
| Image | `763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers5.5.3-cpu-py312-ubuntu22.04` (AWS Deep Learning Container, public account ID, fine to commit) |
| Env | `HF_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct`, `HF_TASK=text-generation` |
| Names | model `qwen25-05b-chat`, config `qwen25-05b-config`, endpoint `qwen25-05b-endpoint` |
| Tag on everything | `project=sagemaker-learning` (user's cost tracking) |
| Network isolation | off (the container must reach the Hugging Face Hub) |
| Startup timeout | 600 s (`ContainerStartupHealthCheckTimeoutInSeconds`) |

## Decisions (with reasons)
1. **Constructs: L1 `CfnModel`, `CfnEndpointConfig`, `CfnEndpoint`** from `aws_cdk.aws_sagemaker`. They map one to one onto the three console objects the user already knows, so the learning transfers. An L2 exists only as the experimental `aws-cdk.aws-sagemaker-alpha` package (unverified whether it supports this HF container pattern cleanly); mention it in the docs as "later", do not use it.
2. **IAM role: create it inside the stack (recommended).** Reasons: the repo is public, so anyone can clone and deploy without a pre-existing role; `cdk destroy` removes it, leaving nothing behind; no account ID in code. Trust principal `sagemaker.amazonaws.com`. Attach the least privilege the container needs: `AmazonSageMakerFullAccess` is what the console used, but prefer a narrower inline set (CloudWatch Logs write, `ecr:GetAuthorizationToken` and image pull from the DLC repo). If the narrow set fails to start the endpoint, fall back to `AmazonSageMakerFullAccess` and note it in the docs. **Escape hatch:** if the CDK context value `role_arn` is set (`cdk deploy -c role_arn=...`), use `iam.Role.from_role_arn` instead and skip creation, so the existing `SageMakerLearningRole` can be reused. Never hard-code an ARN.
3. **Explicit resource names** (the three names above) for parity with milestone 1 and so `apps/chat` works with its default `ENDPOINT_NAME`. Trade-off to document: fixed names block CloudFormation from replacing a resource in place, so changing a name or instance type later may need `destroy` then `deploy`.
4. **Dependencies:** `CfnEndpointConfig` depends on the model; `CfnEndpoint` depends on the config (wire by referencing `.attr_endpoint_config_name` / `.attr_model_name` so CDK infers order).
5. **Config via CDK context, not secrets:** `instance_type` (default `ml.m5.xlarge`), `role_arn` (optional). Account and region come from the active profile (`CDK_DEFAULT_ACCOUNT`, `CDK_DEFAULT_REGION`); pin region `us-east-1` in `Environment`. No account ID anywhere in the repo.
6. **Outputs:** `CfnOutput` for endpoint name and a ready-to-run invoke hint (no account ID).

## Layout
```
infra/cdk/
  app.py                       # App, Tags.of(app).add("project","sagemaker-learning"), one stack
  qwen_endpoint/qwen_stack.py  # QwenEndpointStack
  tests/test_qwen_stack.py     # assertions.Template tests, no AWS needed
  cdk.json                     # "app": "uv run python app.py"
  pyproject.toml, uv.lock      # uv-managed (repo convention)
  README.md                    # PowerShell steps, cost, cleanup
```
Do not commit `cdk.out/`, `.venv/`; add them to `.gitignore`. Commit `cdk.context.json` only if it holds no account ID (otherwise ignore it).

## Versions (state them in the README and pyproject)
- `aws-cdk-lib` >= 2.279 and `constructs` >= 10.0 (2.279.0 was the latest PyPI release seen on 11 Dec 2026; re-check with `uv add aws-cdk-lib` and record the resolved version).
- AWS CDK CLI (Node.js, installed globally via npm) should be the same major.minor family or newer than `aws-cdk-lib`; record `cdk --version`.
- Python >= 3.10. `pytest` for tests.
- Links: [CDK Python guide](https://docs.aws.amazon.com/cdk/v2/guide/work-with-cdk-python.html), [aws_sagemaker API](https://docs.aws.amazon.com/cdk/api/v2/python/aws_cdk.aws_sagemaker.html), [CfnEndpoint](https://docs.aws.amazon.com/cdk/api/v2/python/aws_cdk.aws_sagemaker/CfnEndpoint.html), [bootstrapping](https://docs.aws.amazon.com/cdk/v2/guide/bootstrapping.html). Read the live API docs for exact prop names (`primary_container`, `production_variants`, `container_startup_health_check_timeout_in_seconds`); do not guess.

## Tests (no AWS access)
Using `aws_cdk.assertions.Template.from_stack`:
- exactly one each of `AWS::SageMaker::Model`, `EndpointConfig`, `Endpoint`
- instance type `ml.m5.xlarge`, initial instance count 1
- image URI and both env vars present; `EnableNetworkIsolation` false
- tag `project=sagemaker-learning` on the three resources
- no hard-coded 12-digit account ID in the synthesized template apart from tokens (`Fn::GetAtt`/`AWS::AccountId`)
`uv run pytest` must pass offline. `cdk synth` must succeed offline.

## Runbook (user runs these; write it into `infra/cdk/README.md`)
All commands PowerShell, profile `cdk-deployer` (user's choice). Never print or commit keys.

### 0. Prerequisites check
```powershell
node --version; npm --version; uv --version; aws --version
npm install -g aws-cdk          # CDK CLI
cdk --version
aws sts get-caller-identity --profile cdk-deployer   # confirms which account; do NOT paste the output into docs
```

### 1. Is the account bootstrapped? (status unknown)
```powershell
aws cloudformation describe-stacks --stack-name CDKToolkit --region us-east-1 --profile cdk-deployer
```
If it says the stack does not exist, bootstrap once:
```powershell
cdk bootstrap aws://<YOUR_ACCOUNT_ID>/us-east-1 --profile cdk-deployer
```
Why: CDK needs a staging S3 bucket, an ECR repo and deploy roles. Our stack has no file or Docker assets, but the CLI still expects the bootstrap stack. Cost is near zero (a few S3 objects). **Leftovers:** the `CDKToolkit` CloudFormation stack, an S3 bucket (staging), an ECR repo and IAM roles stay after `cdk destroy`; they are shared by all later CDK stacks, so keep them. Note any `cdk-deployer` permission error (it may lack rights to create the bootstrap roles) and tell the user rather than widening permissions yourself.

### 2. Build and check offline (free)
```powershell
cd infra\cdk
uv sync
uv run pytest
cdk synth --profile cdk-deployer
cdk diff --profile cdk-deployer     # shows exactly what will be created
```

### 3. COST GATE before deploy
State this to the user and wait for a yes:
- Instance `ml.m5.xlarge`, 1 instance, region us-east-1.
- Hourly price: **verify on https://aws.amazon.com/sagemaker-ai/pricing/ (Real-Time Inference, On-Demand, us-east-1) and write the number into the README with the date.** The researcher could not read the real-time table from the page (it renders dynamically); the only figure seen was $0.23/h for ml.m5.xlarge in a training example. Treat ~$0.23/h as an unverified estimate.
- Expected run time: about 5 to 10 minutes to reach InService, plus 15 to 30 minutes of testing, so well under 1 hour (cost on the order of cents to a few tens of cents).
- Billing starts when the endpoint is created and stops when it is deleted.

### 4. Deploy
```powershell
cdk deploy --profile cdk-deployer
```
CloudFormation waits for the endpoint to reach InService (about 5 to 10 min). Failure usually shows in the CloudWatch log group `/aws/sagemaker/Endpoints/qwen25-05b-endpoint`.

### 5. Test-invoke
Option A, CLI (payload in a file because of PowerShell quoting, same as milestone 1):
```powershell
Set-Content -Path payload.json -Encoding ascii -Value '{"inputs":"What is Amazon SageMaker?","parameters":{"max_new_tokens":100}}'
aws sagemaker-runtime invoke-endpoint --region us-east-1 --endpoint-name qwen25-05b-endpoint --content-type application/json --body fileb://payload.json out.json --profile cdk-deployer
Get-Content out.json
```
Option B, the Gradio app: `cd apps\chat; $env:AWS_PROFILE="cdk-deployer"; uv run chat_app.py` (names already match). Do not commit `payload.json`/`out.json`.

### 6. DESTROY and verify (always)
```powershell
cdk destroy --profile cdk-deployer
aws sagemaker list-endpoints --region us-east-1 --profile cdk-deployer
aws sagemaker list-endpoint-configs --region us-east-1 --profile cdk-deployer
aws sagemaker list-models --region us-east-1 --profile cdk-deployer
aws cloudformation describe-stacks --stack-name QwenEndpointStack --region us-east-1 --profile cdk-deployer   # should say it does not exist
```
All three lists must show no `qwen25-05b-*` entries. If `cdk destroy` fails, say so and give the manual deletion order (endpoint, config, model).

## Acceptance
- `uv run pytest` and `cdk synth` pass with no AWS calls.
- README states versions, price (verified, dated), and the destroy-and-verify block.
- No account ID, keys, `cdk.out/`, `.env` committed. `git status` and `git diff --staged` reviewed.
- Add a short "Milestone 1b: same endpoint with CDK" row/section to the root README and a learning note in `docs/`, per CLAUDE.md. Do not run git commands unless asked.
- If the live API or behavior differs from this spec, tell the user and note it in the docs; do not guess.

## End of session checklist (give to the user)
What was built; what is deployed (the stack only exists between `cdk deploy` and `cdk destroy`); what is still running (nothing billable after destroy; bootstrap stack/bucket stay by design); next step (milestone 2, GPU model).
