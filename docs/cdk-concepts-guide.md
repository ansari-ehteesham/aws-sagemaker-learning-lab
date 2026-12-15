# CDK concepts for SageMaker, in plain words

You built the Qwen endpoint by clicking in the console. This guide explains how to build the same thing with code using the AWS Cloud Development Kit (CDK) in Python. The code itself is written by Claude Code from [the spec](specs/cdk-qwen-endpoint-spec.md).

## Why bother
Clicking is good for learning, bad for repeating. With CDK the endpoint is described in a file, you can review it before it costs money, and one command removes it. It also makes a strong portfolio piece.

## The pieces, in order of size
- **App**: the whole program (`app.py`). One app can hold many stacks.
- **Stack**: one deployable unit. It becomes one CloudFormation stack; deleting the stack deletes everything in it. Ours: `QwenEndpointStack`.
- **Construct**: a building block inside a stack, such as a role or an endpoint.
- **L1 constructs (`CfnModel`, `CfnEndpointConfig`, `CfnEndpoint`)**: a thin 1:1 wrapper over the raw CloudFormation resource. You set every property yourself. These match the three console objects (what to run, where and how big, the running service), which is why we use them.
- **L2 constructs**: friendlier wrappers with defaults and helpers. SageMaker's L2s are in a separate, experimental package (`aws-cdk.aws-sagemaker-alpha`). Possible later; not needed now.
- **Tags**: `Tags.of(app).add("project", "sagemaker-learning")` tags every resource so your cost reports can filter by project.

## The commands and why each exists
| Command | What it does | Costs money? |
|---|---|---|
| `cdk bootstrap` | One-time per account and region. Creates a helper CloudFormation stack (`CDKToolkit`) with a staging S3 bucket, an ECR repo and IAM roles that CDK uses to deploy | pennies at most |
| `cdk synth` | Turns your Python into a CloudFormation template (in `cdk.out/`). Nothing is created | no |
| `cdk diff` | Compares the template with what is deployed and shows what will change | no |
| `cdk deploy` | Creates the stack. **The endpoint starts billing here** | yes |
| `cdk destroy` | Deletes the stack and all its resources. **This stops the billing** | stops it |

Think of it as: write, synth (check), diff (preview), deploy (build), test, destroy (clean up).

## What stays after destroy
Bootstrap is shared infrastructure, not part of our stack, so `cdk destroy` leaves the `CDKToolkit` stack, its S3 bucket, ECR repo and roles. They cost almost nothing and every later CDK project reuses them. Keep them. (If you ever remove them, empty the bucket first; check the bootstrapping doc for current behavior.)

## Role: create it or reuse it?
Recommended: let the stack create its own role. Anyone who clones your public repo can deploy it, and `destroy` removes the role too. You can still reuse `SageMakerLearningRole` by passing its ARN as a context value. Either way, no account ID goes in the repo.

## Safety habits
- Run `cdk diff` before every deploy and read it.
- Know the instance type and hourly price before `cdk deploy`.
- After `cdk destroy`, run the list commands in the spec to prove the endpoint is gone.
- Never paste keys or the output of `sts get-caller-identity` into the repo.

## Links
- [CDK developer guide](https://docs.aws.amazon.com/cdk/v2/guide/home.html)
- [Constructs](https://docs.aws.amazon.com/cdk/v2/guide/constructs.html)
- [Bootstrapping](https://docs.aws.amazon.com/cdk/v2/guide/bootstrapping.html)
- [Python API: aws_sagemaker](https://docs.aws.amazon.com/cdk/api/v2/python/aws_cdk.aws_sagemaker.html)
- [SageMaker pricing](https://aws.amazon.com/sagemaker-ai/pricing/)
