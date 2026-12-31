"""Offline tests: they synthesize the template and check it. No AWS access needed.

Only dummy values are used here (a made-up secret name, and a fake "hf_DUMMY" token that is set
inside single tests only). Never put a real token in a test.
"""

import json
import re

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Match, Template

from medgemma2_endpoint.medgemma2_stack import (
    ALLOWED_INSTANCE_TYPES,
    DLC_ACCOUNT_ID,
    IMAGE_URI,
    MedGemma2GpuEndpointStack,
    parse_fallback_instance_types,
    resolve_hf_token,
    validate_instance_type,
    validate_max_model_len,
)

PROJECT_TAG = {"Key": "project", "Value": "sagemaker-learning"}
DUMMY_SECRET = "dummy/not-a-real-secret"
SAGEMAKER_TYPES = (
    "AWS::SageMaker::Model",
    "AWS::SageMaker::EndpointConfig",
    "AWS::SageMaker::Endpoint",
)


def build_template(**stack_kwargs) -> Template:
    stack_kwargs.setdefault("hf_secret_name", DUMMY_SECRET)
    app = cdk.App()
    stack = MedGemma2GpuEndpointStack(
        app,
        "MedGemma2GpuEndpointStack",
        env=cdk.Environment(region="us-east-1"),
        **stack_kwargs,
    )
    cdk.Tags.of(app).add("project", "sagemaker-learning")
    return Template.from_stack(stack)


def variant(template: Template) -> dict:
    config = next(iter(template.find_resources("AWS::SageMaker::EndpointConfig").values()))
    return config["Properties"]["ProductionVariants"][0]


def model_env(template: Template) -> dict:
    model = next(iter(template.find_resources("AWS::SageMaker::Model").values()))
    return model["Properties"]["PrimaryContainer"]["Environment"]


@pytest.fixture(scope="module")
def template() -> Template:
    return build_template()


# --- resources and names ---------------------------------------------------------------
def test_one_of_each_sagemaker_resource(template):
    for resource_type in SAGEMAKER_TYPES:
        template.resource_count_is(resource_type, 1)


def test_names_are_prefixed_and_do_not_clash(template):
    template.has_resource_properties("AWS::SageMaker::Model", {"ModelName": "medgemma2-cdk-model"})
    template.has_resource_properties(
        "AWS::SageMaker::EndpointConfig", {"EndpointConfigName": "medgemma2-cdk-config"}
    )
    template.has_resource_properties(
        "AWS::SageMaker::Endpoint", {"EndpointName": "medgemma2-cdk-endpoint"}
    )


# --- instance type, driver image, timeouts ---------------------------------------------
def test_default_instance_ami_and_timeouts(template):
    template.has_resource_properties(
        "AWS::SageMaker::EndpointConfig",
        {
            "ProductionVariants": [
                Match.object_like(
                    {
                        "InstanceType": "ml.g5.xlarge",
                        "InitialInstanceCount": 1,
                        "InferenceAmiVersion": "al2023-ami-sagemaker-inference-gpu-4-1",
                        "ContainerStartupHealthCheckTimeoutInSeconds": 900,
                        "ModelDataDownloadTimeoutInSeconds": 900,
                    }
                )
            ]
        },
    )


def test_volume_size_is_not_set(template):
    assert "VolumeSizeInGB" not in variant(template)


def test_instance_type_can_be_overridden():
    t = build_template(instance_type="ml.g6.xlarge")
    assert variant(t)["InstanceType"] == "ml.g6.xlarge"


@pytest.mark.parametrize("instance_type", ALLOWED_INSTANCE_TYPES)
def test_every_allowed_type_synthesizes(instance_type):
    assert variant(build_template(instance_type=instance_type))["InstanceType"] == instance_type


@pytest.mark.parametrize("bad", ["ml.g5.xlrge", "ml.m5.xlarge", "ml.p4d.24xlarge", "g5.xlarge"])
def test_invalid_instance_type_raises(bad):
    with pytest.raises(ValueError, match="Unsupported instance_type"):
        build_template(instance_type=bad)
    with pytest.raises(ValueError, match="Unsupported instance_type"):
        validate_instance_type(bad)


# --- optional fallback pools ------------------------------------------------------------
def test_pools_are_off_by_default(template):
    assert "InstancePools" not in variant(template)
    assert "VariantInstanceProvisionTimeoutInSeconds" not in variant(template)


def test_fallback_pools_replace_instance_type():
    v = variant(build_template(fallback_instance_types="ml.g5.xlarge,ml.g6.xlarge"))
    assert "InstanceType" not in v  # the API takes instance_type OR instance_pools
    assert v["InstancePools"] == [
        {"InstanceType": "ml.g5.xlarge", "Priority": 1},
        {"InstanceType": "ml.g6.xlarge", "Priority": 2},
    ]
    assert v["VariantInstanceProvisionTimeoutInSeconds"] == 1200
    assert v["InferenceAmiVersion"] == "al2023-ami-sagemaker-inference-gpu-4-1"


def test_fallback_list_is_validated():
    assert parse_fallback_instance_types(None) == []
    assert parse_fallback_instance_types("") == []
    assert parse_fallback_instance_types(" ml.g5.xlarge , ml.g6.xlarge ") == [
        "ml.g5.xlarge",
        "ml.g6.xlarge",
    ]
    with pytest.raises(ValueError, match="Unsupported instance_type"):
        parse_fallback_instance_types("ml.g5.xlarge,ml.typo.xlarge")
    with pytest.raises(ValueError, match="at least two"):
        parse_fallback_instance_types("ml.g5.xlarge")
    with pytest.raises(ValueError, match="duplicates"):
        parse_fallback_instance_types("ml.g5.xlarge,ml.g5.xlarge")


def test_instance_type_and_fallback_together_is_refused():
    with pytest.raises(ValueError, match="not both"):
        build_template(instance_type="ml.g5.xlarge", fallback_instance_types="ml.g5.xlarge,ml.g6.xlarge")


# --- container: image, env vars, network ------------------------------------------------
def test_image_and_network_isolation(template):
    template.has_resource_properties(
        "AWS::SageMaker::Model",
        {
            "EnableNetworkIsolation": False,
            "PrimaryContainer": Match.object_like({"Image": IMAGE_URI}),
        },
    )
    assert IMAGE_URI == (
        "763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-vllm"
        ":0.28.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04"
    )


def test_container_environment_values_are_exact_strings(template):
    env = model_env(template)
    assert env["SM_VLLM_MODEL"] == "google/medgemma-2-E4B-it"
    assert env["SM_VLLM_DTYPE"] == "bfloat16"
    assert env["SM_VLLM_MAX_MODEL_LEN"] == "8192"
    assert json.loads(env["SM_VLLM_LIMIT_MM_PER_PROMPT"]) == {"image": 2, "audio": 0}
    # The two crash fixes found on the console build.
    assert env["VLLM_USE_V2_MODEL_RUNNER"] == "0"
    assert env["SM_VLLM_KV_TRANSFER_CONFIG"] == "false"
    assert all(isinstance(value, str) for value in env.values())
    assert set(env) == {
        "SM_VLLM_MODEL",
        "HF_TOKEN",
        "SM_VLLM_DTYPE",
        "SM_VLLM_MAX_MODEL_LEN",
        "SM_VLLM_LIMIT_MM_PER_PROMPT",
        "VLLM_USE_V2_MODEL_RUNNER",
        "SM_VLLM_KV_TRANSFER_CONFIG",
    }


def test_max_model_len_override_from_context_string():
    # Context values from the command line are strings.
    assert model_env(build_template(max_model_len="4096"))["SM_VLLM_MAX_MODEL_LEN"] == "4096"
    assert model_env(build_template(max_model_len=4096))["SM_VLLM_MAX_MODEL_LEN"] == "4096"


@pytest.mark.parametrize("bad", ["0", "-5", "abc", "", None, "8192.5"])
def test_invalid_max_model_len_raises(bad):
    with pytest.raises(ValueError, match="max_model_len"):
        validate_max_model_len(bad)
    with pytest.raises(ValueError, match="max_model_len"):
        build_template(max_model_len=bad)


# --- Hugging Face token handling ---------------------------------------------------------
def test_secret_route_uses_a_dynamic_reference_and_no_token(template, monkeypatch):
    text = json.dumps(template.to_json())
    assert "resolve:secretsmanager" in text
    assert DUMMY_SECRET in model_env(template)["HF_TOKEN"]
    assert not re.search(r"hf_[A-Za-z0-9]{6,}", text)


def test_token_in_environment_is_ignored_unless_asked_for(monkeypatch):
    # A token that merely sits in your shell must never leak into the template.
    monkeypatch.setenv("HF_TOKEN", "hf_DUMMYSHOULDNOTAPPEAR")
    text = json.dumps(build_template().to_json())
    assert "hf_DUMMYSHOULDNOTAPPEAR" not in text
    assert "resolve:secretsmanager" in text


def test_env_fallback_is_opt_in_and_uses_the_variable(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_DUMMY")
    t = build_template(hf_token_from_env=True)
    assert model_env(t)["HF_TOKEN"] == "hf_DUMMY"
    assert "resolve:secretsmanager" not in json.dumps(t.to_json())


def test_env_fallback_fails_fast_when_variable_missing(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        build_template(hf_token_from_env=True)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        resolve_hf_token(None, token_from_env=True, environ={})


@pytest.mark.parametrize("bad", [None, "", "has:colon", "has space", "x" * 600])
def test_invalid_secret_name_fails_fast(bad):
    with pytest.raises(ValueError, match="Secrets Manager name"):
        resolve_hf_token(bad)


# --- tags, role, account ID --------------------------------------------------------------
def test_project_tag_on_the_three_resources_and_the_role(template):
    for resource_type in (*SAGEMAKER_TYPES, "AWS::IAM::Role"):
        template.has_resource_properties(resource_type, {"Tags": Match.array_with([PROJECT_TAG])})


def test_dependencies_are_wired_by_reference(template):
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
                "Statement": [Match.object_like({"Principal": {"Service": "sagemaker.amazonaws.com"}})]
            }
        },
    )


def test_narrow_policy_targets_the_vllm_repo_and_not_the_secret(template):
    text = json.dumps(template.find_resources("AWS::IAM::Policy"))
    assert "repository/huggingface-vllm" in text
    assert "huggingface-pytorch-inference" not in text
    # CloudFormation resolves the secret, so the role needs no Secrets Manager access.
    assert "secretsmanager" not in text


def test_model_waits_for_role_permissions(template):
    model = next(iter(template.find_resources("AWS::SageMaker::Model").values()))
    assert any("ExecutionRoleDefaultPolicy" in d for d in model["DependsOn"])


def test_existing_role_arn_skips_role_creation():
    arn = "arn:aws:iam::123456789012:role/Example"  # dummy ID, test only
    t = build_template(role_arn=arn)
    t.resource_count_is("AWS::IAM::Role", 0)
    t.has_resource_properties("AWS::SageMaker::Model", {"ExecutionRoleArn": arn})


def test_full_access_fallback_attaches_managed_policy():
    roles = build_template(use_full_access_policy=True).find_resources("AWS::IAM::Role")
    assert "AmazonSageMakerFullAccess" in json.dumps(roles)


def test_default_role_does_not_use_full_access(template):
    assert "AmazonSageMakerFullAccess" not in json.dumps(template.find_resources("AWS::IAM::Role"))


def test_outputs_have_reminder_and_no_account_id(template):
    outputs = template.to_json()["Outputs"]
    assert set(outputs) == {"EndpointName", "InstanceType", "InvokeHint", "Reminder"}
    assert "cdk destroy" in outputs["Reminder"]["Value"]


def test_no_hard_coded_account_id(template):
    # The only 12-digit number allowed is AWS's public Deep Learning Container registry.
    text = json.dumps(template.to_json())
    found = set(re.findall(r"(?<!\d)\d{12}(?!\d)", text))
    assert found <= {DLC_ACCOUNT_ID}, f"unexpected 12-digit IDs: {found - {DLC_ACCOUNT_ID}}"
