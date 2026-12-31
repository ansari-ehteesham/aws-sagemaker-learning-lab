"""CDK stack that serves MedGemma 2 (E4B) on one SageMaker GPU endpoint.

Requires: aws-cdk-lib >= 2.279, constructs >= 10.0 (see pyproject.toml / uv.lock).

Like the Qwen stack, it holds the three SageMaker objects you would create by hand:

    Model          -> WHAT to run  (container image, env vars, execution role)
    EndpointConfig -> WHERE/HOW BIG (GPU instance type, timeouts, driver image)
    Endpoint       -> the RUNNING service (this is the part that bills by the hour)

We use the low-level "L1" constructs (CfnModel, CfnEndpointConfig, CfnEndpoint) because they
map one to one onto those three objects. See docs/cdk-concepts-guide.md.

What is different from the CPU stack: a GPU needs a newer driver image (InferenceAmiVersion),
the model weights are about 15 GB (long download and start-up timeouts), and the model is
gated on Hugging Face, so a token is needed. The token is read from AWS Secrets Manager by
CloudFormation at deploy time and is never written into this repo or the template.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence

from aws_cdk import (
    Aws,
    CfnOutput,
    SecretValue,
    Stack,
    aws_iam as iam,
    aws_sagemaker as sagemaker,
)
from constructs import Construct

# --- Fixed facts (verified on the working console-built endpoint, 16 Dec 2026) ----------
# AWS Deep Learning Container (Hugging Face vLLM, GPU). The account ID in the URI belongs to
# AWS's public DLC registry, not to this project's owner, so it is fine to commit.
DLC_ACCOUNT_ID = "763104351884"
DLC_REPO_NAME = "huggingface-vllm"
IMAGE_URI = (
    f"{DLC_ACCOUNT_ID}.dkr.ecr.us-east-1.amazonaws.com/{DLC_REPO_NAME}"
    ":0.28.0-transformers5.15.0-gpu-py312-cu130-ubuntu24.04"
)

HF_MODEL_ID = "google/medgemma-2-E4B-it"

# Explicit names, all prefixed "medgemma2-cdk-" so this stack never clashes with the
# console-made "medgemma2-e4b-*" resources or with the Qwen stack. Trade-off: CloudFormation
# cannot replace a resource that has a fixed name, so changing the instance type later means
# `cdk destroy` followed by `cdk deploy`.
MODEL_NAME = "medgemma2-cdk-model"
ENDPOINT_CONFIG_NAME = "medgemma2-cdk-config"
ENDPOINT_NAME = "medgemma2-cdk-endpoint"

# Default and allowed GPU instance types (all 24 GB or more, enough for bf16 E4B weights).
#   ml.g5.xlarge  : 1x NVIDIA A10G, 24 GB. Worked on 16 Dec 2026.
#   ml.g6.xlarge  : 1x NVIDIA L4, 24 GB. Hit InsufficientInstanceCapacity at times.
#   ml.g6e.xlarge : 1x NVIDIA L40S, 48 GB. Roomier, dearer.
DEFAULT_INSTANCE_TYPE = "ml.g5.xlarge"
ALLOWED_INSTANCE_TYPES = ("ml.g5.xlarge", "ml.g6.xlarge", "ml.g6e.xlarge")
INSTANCE_COUNT = 1

# The image is built for CUDA 13; SageMaker's default GPU AMI is older and would fail to
# start it. This AMI has driver 580 / CUDA 13.0.
INFERENCE_AMI_VERSION = "al2023-ami-sagemaker-inference-gpu-4-1"

# About 15 GB of weights are downloaded at start-up, so give both phases 15 minutes.
STARTUP_TIMEOUT_SECONDS = 900
MODEL_DOWNLOAD_TIMEOUT_SECONDS = 900
# Only used with fallback pools: SageMaker may need to try several instance types in turn.
POOL_PROVISION_TIMEOUT_SECONDS = 1200

DEFAULT_MAX_MODEL_LEN = 8192
DEFAULT_HF_SECRET_NAME = "sagemaker-learning/hf-token"

# Secrets Manager names allow letters, digits and / _ + = . @ -. Anything else (a ":" most of
# all) would corrupt the CloudFormation dynamic reference, so reject it up front.
_SECRET_NAME = re.compile(r"^[A-Za-z0-9/_+=.@-]{1,512}$")


# --- Validation helpers (importable, so tests can trigger the errors) ---------------------
def validate_instance_type(instance_type: str) -> str:
    """Return the instance type if it is on the allow-list, else raise a clear error.

    Failing at synth time costs nothing; a typo that reached SageMaker would be a
    20-minute failed deploy.
    """
    if instance_type not in ALLOWED_INSTANCE_TYPES:
        raise ValueError(
            f"Unsupported instance_type {instance_type!r}. "
            f"Choose one of: {', '.join(ALLOWED_INSTANCE_TYPES)}."
        )
    return instance_type


def parse_fallback_instance_types(value: str | Sequence[str] | None) -> list[str]:
    """Turn `-c fallback_instance_types=ml.g5.xlarge,ml.g6.xlarge` into a validated list.

    Returns [] when nothing was given (pools stay off). Every entry must be on the
    allow-list and appear only once; priority follows the order given (first = 1).
    """
    if value is None:
        return []
    items = value.split(",") if isinstance(value, str) else list(value)
    types = [item.strip() for item in items if item.strip()]
    if not types:
        return []
    if len(types) < 2:
        raise ValueError(
            "fallback_instance_types needs at least two instance types "
            "(use instance_type for a single one)."
        )
    if len(set(types)) != len(types):
        raise ValueError(f"fallback_instance_types has duplicates: {', '.join(types)}.")
    for instance_type in types:
        validate_instance_type(instance_type)
    return types


def validate_max_model_len(value: int | str) -> int:
    """Return max_model_len as a positive integer (context values arrive as strings)."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"max_model_len must be a whole number, got {value!r}.") from None
    if number <= 0:
        raise ValueError(f"max_model_len must be greater than 0, got {number}.")
    return number


def resolve_hf_token(
    secret_name: str | None,
    token_from_env: bool = False,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Return what goes into the container's HF_TOKEN variable.

    Default route: a CloudFormation dynamic reference to a Secrets Manager secret that you
    created by hand. CloudFormation looks the value up at deploy time, so the token is NOT in
    the synthesized template, `cdk.out/` or git.

    Fallback route (only when `token_from_env` is true): the HF_TOKEN environment variable
    is copied into the template, i.e. into `cdk.out/`. It is never used unless asked for, so a
    token that merely happens to be set on your machine cannot leak into the template.
    """
    if token_from_env:
        token = (environ if environ is not None else os.environ).get("HF_TOKEN", "")
        if not token:
            raise ValueError(
                "hf_token_from_env is true but the HF_TOKEN environment variable is empty. "
                "Set it, or drop the flag to read the token from Secrets Manager."
            )
        return token

    if not secret_name or not _SECRET_NAME.match(secret_name):
        raise ValueError(
            f"hf_secret_name {secret_name!r} is not a valid Secrets Manager name "
            "(letters, digits and / _ + = . @ - only). Create the secret first, see the README."
        )
    # unsafe_unwrap() only emits the dynamic reference text "{{resolve:secretsmanager:...}}",
    # not the secret itself.
    return SecretValue.secrets_manager(secret_name).unsafe_unwrap()


def container_environment(max_model_len: int, hf_token: str) -> dict[str, str]:
    """The container's environment variables. Every value must be a string."""
    return {
        # Which model to download from the Hugging Face Hub and serve.
        "SM_VLLM_MODEL": HF_MODEL_ID,
        # The model is gated: the token proves you accepted Google's terms.
        "HF_TOKEN": hf_token,
        # Native precision, about 16 GB of weights.
        "SM_VLLM_DTYPE": "bfloat16",
        # Caps the KV-cache (conversation memory) so the model fits in 24 GB.
        "SM_VLLM_MAX_MODEL_LEN": str(max_model_len),
        # At most 2 images per request; 0 audio clips so no memory is reserved for audio.
        "SM_VLLM_LIMIT_MM_PER_PROMPT": json.dumps({"image": 2, "audio": 0}),
        # Crash fix: without it vLLM 0.28 died with a KeyError while building the KV cache.
        "VLLM_USE_V2_MODEL_RUNNER": "0",
        # Crash fix, same error: the image auto-enables an LMCache connector that clashes with
        # the Gemma 4 layers (cause not fully verified, the fix is).
        "SM_VLLM_KV_TRANSFER_CONFIG": "false",
    }


class MedGemma2GpuEndpointStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        instance_type: str | None = None,
        fallback_instance_types: str | Sequence[str] | None = None,
        max_model_len: int | str = DEFAULT_MAX_MODEL_LEN,
        hf_secret_name: str | None = DEFAULT_HF_SECRET_NAME,
        hf_token_from_env: bool = False,
        role_arn: str | None = None,
        use_full_access_policy: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Validate everything first: a bad value fails here, offline, before any AWS call.
        pool_types = parse_fallback_instance_types(fallback_instance_types)
        if pool_types and instance_type:
            raise ValueError(
                "Use either instance_type or fallback_instance_types, not both "
                "(with pools the API takes the types from the list)."
            )
        chosen_type = validate_instance_type(instance_type or DEFAULT_INSTANCE_TYPE)
        model_len = validate_max_model_len(max_model_len)
        hf_token = resolve_hf_token(hf_secret_name, hf_token_from_env)

        execution_role_arn, created_role = self._execution_role(role_arn, use_full_access_policy)

        # 1) Model: what to run.
        model = sagemaker.CfnModel(
            self,
            "Model",
            model_name=MODEL_NAME,
            execution_role_arn=execution_role_arn,
            # Off on purpose: the container must reach the Hugging Face Hub.
            enable_network_isolation=False,
            primary_container=sagemaker.CfnModel.ContainerDefinitionProperty(
                image=IMAGE_URI,
                environment=container_environment(model_len, hf_token),
            ),
        )

        if created_role is not None:
            # The role's permissions live in a separate IAM::Policy resource. Only the
            # role's ARN is referenced above, so without this line CloudFormation could
            # create the model (and then the endpoint) before the permissions are attached.
            model.node.add_dependency(created_role)

        # 2) Endpoint config: where and how big.
        # Referencing model.attr_model_name makes CDK add the dependency for us,
        # so the config is only created after the model exists.
        # Not set on purpose: volume_size_in_gb. The default storage of a g5.xlarge held the
        # 15 GB of weights fine; it is the knob to turn if a bigger model runs out of disk.
        variant_args: dict = dict(
            variant_name="AllTraffic",
            model_name=model.attr_model_name,
            initial_instance_count=INSTANCE_COUNT,
            initial_variant_weight=1.0,
            inference_ami_version=INFERENCE_AMI_VERSION,
            container_startup_health_check_timeout_in_seconds=STARTUP_TIMEOUT_SECONDS,
            model_data_download_timeout_in_seconds=MODEL_DOWNLOAD_TIMEOUT_SECONDS,
        )
        if pool_types:
            # The API takes instance_type OR instance_pools, never both.
            variant_args["instance_pools"] = [
                sagemaker.CfnEndpointConfig.InstancePoolProperty(
                    instance_type=pool_type, priority=priority
                )
                for priority, pool_type in enumerate(pool_types, start=1)
            ]
            variant_args["variant_instance_provision_timeout_in_seconds"] = (
                POOL_PROVISION_TIMEOUT_SECONDS
            )
        else:
            variant_args["instance_type"] = chosen_type

        endpoint_config = sagemaker.CfnEndpointConfig(
            self,
            "EndpointConfig",
            endpoint_config_name=ENDPOINT_CONFIG_NAME,
            production_variants=[sagemaker.CfnEndpointConfig.ProductionVariantProperty(**variant_args)],
        )

        # 3) Endpoint: the running service. Billing starts when a machine is assigned.
        endpoint = sagemaker.CfnEndpoint(
            self,
            "Endpoint",
            endpoint_name=ENDPOINT_NAME,
            endpoint_config_name=endpoint_config.attr_endpoint_config_name,
        )

        CfnOutput(self, "EndpointName", value=endpoint.attr_endpoint_name)
        CfnOutput(
            self,
            "InstanceType",
            value=("pools (priority order): " + ", ".join(pool_types)) if pool_types else chosen_type,
        )
        CfnOutput(
            self,
            "InvokeHint",
            value=(
                "cd infra\\cdk-medgemma2; uv run python scripts/invoke_text.py "
                f"(uses ENDPOINT_NAME, default {ENDPOINT_NAME})"
            ),
        )
        CfnOutput(self, "Reminder", value="Delete when done: cdk destroy")

    def _execution_role(
        self, role_arn: str | None, use_full_access_policy: bool
    ) -> tuple[str, iam.Role | None]:
        """Return (role ARN, created role or None); creates the role unless an ARN is supplied."""
        if role_arn:
            # Escape hatch: reuse an existing role (e.g. SageMakerLearningRole).
            # `cdk deploy -c role_arn=...`. We never hard-code an ARN.
            return iam.Role.from_role_arn(self, "ExistingRole", role_arn).role_arn, None

        # Created inside the stack so anyone who clones this public repo can deploy
        # it, and `cdk destroy` removes the role too.
        role = iam.Role(
            self,
            "ExecutionRole",
            assumed_by=iam.ServicePrincipal("sagemaker.amazonaws.com"),
            description="Execution role for the MedGemma 2 SageMaker endpoint (CDK-managed)",
        )

        if use_full_access_policy:
            # Fallback if the narrow policy below is not enough to start the endpoint
            # (this is what the console build used). Broad: fine for a learning account.
            role.add_managed_policy(
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess")
            )
            return role.role_arn, role

        # Narrow policy: only what the container needs to start and log. The role needs no
        # access to the Hugging Face secret: CloudFormation resolves it at deploy time, the
        # container never reads Secrets Manager.
        role.add_to_policy(
            iam.PolicyStatement(
                sid="PullImageAuth",
                actions=["ecr:GetAuthorizationToken"],
                resources=["*"],  # this action does not support resource-level scoping
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                sid="PullImageFromDlcRepo",
                actions=[
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:BatchGetImage",
                    "ecr:GetDownloadUrlForLayer",
                ],
                resources=[
                    f"arn:{Aws.PARTITION}:ecr:{Aws.REGION}:{DLC_ACCOUNT_ID}:repository/{DLC_REPO_NAME}"
                ],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                sid="WriteLogs",
                actions=[
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:DescribeLogStreams",
                    "logs:PutLogEvents",
                ],
                resources=[
                    f"arn:{Aws.PARTITION}:logs:{Aws.REGION}:{Aws.ACCOUNT_ID}:log-group:/aws/sagemaker/*"
                ],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                sid="PublishMetrics",
                actions=["cloudwatch:PutMetricData"],
                resources=["*"],  # this action does not support resource-level scoping
            )
        )
        return role.role_arn, role
