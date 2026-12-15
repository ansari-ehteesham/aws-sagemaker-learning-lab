# Milestone 1b: the same endpoint with AWS CDK

Status: **done (16 Dec 2026).** Deployed with `cdk deploy`, tested, then removed with `cdk destroy`; nothing billable is left. Code: [`infra/cdk/`](../infra/cdk/README.md).

## What changed from milestone 1
In milestone 1 I clicked through the console to make a Model, an Endpoint configuration and an Endpoint. Here the same three objects are described in Python (`infra/cdk/qwen_endpoint/qwen_stack.py`). One command builds them, one removes them, and a reviewer can read exactly what will exist before it costs anything.

## What I learned
- **Infrastructure as code** means the file is the source of truth, so anyone can recreate the setup from the repo.
- **`cdk synth` and `cdk diff` are free previews**; only `cdk deploy` creates resources, and for an endpoint that is when billing starts.
- **Tests without AWS**: `aws_cdk.assertions.Template` checks the generated CloudFormation, so I can assert the instance type, the image, the tags and that no account ID is hard-coded, all offline.
- **Order matters.** The endpoint config must wait for the model, and the model must wait for the role's permissions. Referencing another resource's attribute makes CDK add the dependency, but a role's policy is a separate resource, so that one needs an explicit `add_dependency`.
- **Bootstrap** is one-time shared setup (an S3 bucket, an ECR repo and roles). It survives `cdk destroy` on purpose.

## Result of the live test
- `cdk deploy` took about 5 minutes (305 s of deployment) and the endpoint reached InService.
- The **narrow IAM role worked first time**; the `AmazonSageMakerFullAccess` fallback (`-c use_full_access_policy=true`) was not needed.
- A direct `invoke-endpoint` call and the chat app in `apps/chat/` both returned answers (about 4 to 12 s per reply on CPU).
- `cdk destroy` removed the stack. Afterwards no `qwen25-05b-*` endpoint, config or model existed and the stack was gone; the shared `CDKToolkit` bootstrap stack stayed, as intended.
- The model answered "I am Claude, made by Anthropic" when asked its name. It is still Qwen2.5-0.5B (see the endpoint's model ID and logs). A 0.5B model has no reliable self-knowledge, so never trust a model's claims about itself.

## Open points
- The hourly price for `ml.m5.xlarge` is still to be verified on the AWS pricing page; the README cost gate has a blank for it.
