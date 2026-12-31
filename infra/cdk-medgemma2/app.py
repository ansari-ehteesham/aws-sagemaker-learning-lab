#!/usr/bin/env python3
"""CDK app entry point: one stack, everything tagged project=sagemaker-learning.

Optional settings come from CDK context. None of them holds a secret:
    cdk deploy -c instance_type=ml.g6.xlarge                 # ml.g5.xlarge (default), ml.g6.xlarge, ml.g6e.xlarge
    cdk deploy -c fallback_instance_types=ml.g5.xlarge,ml.g6.xlarge   # stretch: try types in order
    cdk deploy -c max_model_len=4096                         # default 8192
    cdk deploy -c hf_secret_name=my/secret                   # default sagemaker-learning/hf-token
    cdk deploy -c hf_token_from_env=true                     # last resort: copies $env:HF_TOKEN into cdk.out/
    cdk deploy -c role_arn=<ARN of an existing SageMaker execution role>
    cdk deploy -c use_full_access_policy=true                # fallback if the narrow role fails
"""

import os

import aws_cdk as cdk

from medgemma2_endpoint.medgemma2_stack import DEFAULT_HF_SECRET_NAME, MedGemma2GpuEndpointStack


def flag(value) -> bool:
    """Context flags arrive as strings on the command line ("true") or booleans from cdk.json."""
    return str(value).lower() == "true"


app = cdk.App()
ctx = app.node.try_get_context

MedGemma2GpuEndpointStack(
    app,
    "MedGemma2GpuEndpointStack",
    instance_type=ctx("instance_type"),
    fallback_instance_types=ctx("fallback_instance_types"),
    max_model_len=ctx("max_model_len") or 8192,
    hf_secret_name=ctx("hf_secret_name") or DEFAULT_HF_SECRET_NAME,
    hf_token_from_env=flag(ctx("hf_token_from_env")),
    role_arn=ctx("role_arn"),
    use_full_access_policy=flag(ctx("use_full_access_policy")),
    # Account comes from the active AWS profile; region is pinned. No account ID in code.
    env=cdk.Environment(account=os.getenv("CDK_DEFAULT_ACCOUNT"), region="us-east-1"),
)

# Tags every taggable resource so cost reports can filter by project.
cdk.Tags.of(app).add("project", "sagemaker-learning")

app.synth()
