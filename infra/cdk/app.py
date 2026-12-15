#!/usr/bin/env python3
"""CDK app entry point: one stack, everything tagged project=sagemaker-learning.

Optional settings come from CDK context, never from secrets:
    cdk deploy -c instance_type=ml.m5.large
    cdk deploy -c role_arn=<ARN of an existing SageMaker execution role>
    cdk deploy -c use_full_access_policy=true   # fallback if the narrow role fails
"""

import os

import aws_cdk as cdk

from qwen_endpoint.qwen_stack import DEFAULT_INSTANCE_TYPE, QwenEndpointStack

app = cdk.App()

QwenEndpointStack(
    app,
    "QwenEndpointStack",
    instance_type=app.node.try_get_context("instance_type") or DEFAULT_INSTANCE_TYPE,
    role_arn=app.node.try_get_context("role_arn"),
    use_full_access_policy=str(app.node.try_get_context("use_full_access_policy")).lower() == "true",
    # Account comes from the active AWS profile; region is pinned. No account ID in code.
    env=cdk.Environment(account=os.getenv("CDK_DEFAULT_ACCOUNT"), region="us-east-1"),
)

# Tags every taggable resource so cost reports can filter by project.
cdk.Tags.of(app).add("project", "sagemaker-learning")

app.synth()
