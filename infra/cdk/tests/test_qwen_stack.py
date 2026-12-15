"""Offline tests: they synthesize the template and check it. No AWS access needed."""

import json
import re

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Match, Template

from qwen_endpoint.qwen_stack import DLC_ACCOUNT_ID, IMAGE_URI, QwenEndpointStack

PROJECT_TAG = {"Key": "project", "Value": "sagemaker-learning"}


def build_template(**stack_kwargs) -> Template:
    app = cdk.App()
    stack = QwenEndpointStack(
        app,
        "QwenEndpointStack",
        env=cdk.Environment(region="us-east-1"),
        **stack_kwargs,
    )
    cdk.Tags.of(app).add("project", "sagemaker-learning")
    return Template.from_stack(stack)


@pytest.fixture(scope="module")
def template() -> Template:
    return build_template()


def test_one_of_each_sagemaker_resource(template):
    template.resource_count_is("AWS::SageMaker::Model", 1)
    template.resource_count_is("AWS::SageMaker::EndpointConfig", 1)
    template.resource_count_is("AWS::SageMaker::Endpoint", 1)


def test_names_match_milestone_1(template):
    template.has_resource_properties("AWS::SageMaker::Model", {"ModelName": "qwen25-05b-chat"})
    template.has_resource_properties(
        "AWS::SageMaker::EndpointConfig", {"EndpointConfigName": "qwen25-05b-config"}
    )
    template.has_resource_properties(
        "AWS::SageMaker::Endpoint", {"EndpointName": "qwen25-05b-endpoint"}
    )


def test_instance_type_count_and_timeout(template):
    template.has_resource_properties(
        "AWS::SageMaker::EndpointConfig",
        {
            "ProductionVariants": [
                Match.object_like(
                    {
                        "InstanceType": "ml.m5.xlarge",
                        "InitialInstanceCount": 1,
                        "ContainerStartupHealthCheckTimeoutInSeconds": 600,
                    }
                )
            ]
        },
    )


def test_instance_type_can_be_overridden():
    t = build_template(instance_type="ml.m5.large")
    t.has_resource_properties(
        "AWS::SageMaker::EndpointConfig",
        {"ProductionVariants": [Match.object_like({"InstanceType": "ml.m5.large"})]},
    )


def test_container_image_env_and_network_isolation(template):
    template.has_resource_properties(
        "AWS::SageMaker::Model",
        {
            "EnableNetworkIsolation": False,
            "PrimaryContainer": {
                "Image": IMAGE_URI,
                "Environment": {
                    "HF_MODEL_ID": "Qwen/Qwen2.5-0.5B-Instruct",
                    "HF_TASK": "text-generation",
                },
            },
        },
    )


def test_project_tag_on_the_three_resources(template):
    for resource_type in (
        "AWS::SageMaker::Model",
        "AWS::SageMaker::EndpointConfig",
        "AWS::SageMaker::Endpoint",
    ):
        template.has_resource_properties(resource_type, {"Tags": Match.array_with([PROJECT_TAG])})


def test_dependencies_are_wired_by_reference(template):
    # Using GetAtt (not plain strings) is what makes CloudFormation create them in order.
    template.has_resource_properties(
        "AWS::SageMaker::EndpointConfig",
        {
            "ProductionVariants": [
                Match.object_like({"ModelName": {"Fn::GetAtt": [Match.string_like_regexp("Model.*"), "ModelName"]}})
            ]
        },
    )
    template.has_resource_properties(
        "AWS::SageMaker::Endpoint",
        {"EndpointConfigName": {"Fn::GetAtt": [Match.string_like_regexp("EndpointConfig.*"), "EndpointConfigName"]}},
    )


def test_role_is_created_and_trusts_sagemaker(template):
    template.resource_count_is("AWS::IAM::Role", 1)
    template.has_resource_properties(
        "AWS::IAM::Role",
        {
            "AssumeRolePolicyDocument": {
                "Statement": [
                    Match.object_like({"Principal": {"Service": "sagemaker.amazonaws.com"}})
                ]
            }
        },
    )


def test_model_waits_for_role_permissions(template):
    # The IAM policy is a separate resource; the model must be created after it.
    model = next(iter(template.find_resources("AWS::SageMaker::Model").values()))
    assert any("ExecutionRoleDefaultPolicy" in d for d in model["DependsOn"])


def test_existing_role_arn_skips_role_creation():
    arn = "arn:aws:iam::123456789012:role/Example"
    t = build_template(role_arn=arn)
    t.resource_count_is("AWS::IAM::Role", 0)
    t.has_resource_properties("AWS::SageMaker::Model", {"ExecutionRoleArn": arn})


def test_full_access_fallback_attaches_managed_policy():
    t = build_template(use_full_access_policy=True)
    roles = t.find_resources("AWS::IAM::Role")
    assert "AmazonSageMakerFullAccess" in json.dumps(roles)


def test_default_role_does_not_use_full_access(template):
    roles = template.find_resources("AWS::IAM::Role")
    assert "AmazonSageMakerFullAccess" not in json.dumps(roles)


def test_no_hard_coded_account_id(template):
    # The only 12-digit number allowed is AWS's public Deep Learning Container registry.
    # The account of the person deploying must appear only as a token (AWS::AccountId).
    text = json.dumps(template.to_json())
    found = set(re.findall(r"(?<!\d)\d{12}(?!\d)", text))
    assert found <= {DLC_ACCOUNT_ID}, f"unexpected 12-digit IDs: {found - {DLC_ACCOUNT_ID}}"
