"""CDK stack that recreates the milestone 1 Qwen endpoint as code.

Requires: aws-cdk-lib >= 2.279, constructs >= 10.0 (see pyproject.toml / uv.lock).

The stack holds the same three SageMaker objects you created by hand in the console:

    Model          -> WHAT to run  (container image, env vars, execution role)
    EndpointConfig -> WHERE/HOW BIG (instance type and count)
    Endpoint       -> the RUNNING service (this is the part that bills by the hour)

We use the low-level "L1" constructs (CfnModel, CfnEndpointConfig, CfnEndpoint)
because they map one to one onto those three objects. See docs/cdk-concepts-guide.md.
"""

from aws_cdk import Aws, CfnOutput, Stack, aws_iam as iam, aws_sagemaker as sagemaker
from constructs import Construct

# --- Fixed facts from milestone 1 -------------------------------------------------
# AWS Deep Learning Container (Hugging Face PyTorch inference, CPU). The account ID
# in the URI belongs to AWS's public DLC registry, not to this project's owner.
DLC_ACCOUNT_ID = "763104351884"
DLC_REPO_NAME = "huggingface-pytorch-inference"
IMAGE_URI = (
    f"{DLC_ACCOUNT_ID}.dkr.ecr.us-east-1.amazonaws.com/{DLC_REPO_NAME}"
    ":2.6.0-transformers5.5.3-cpu-py312-ubuntu22.04"
)

HF_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
HF_TASK = "text-generation"

# Explicit names keep parity with milestone 1 and let apps/chat work with its
# default ENDPOINT_NAME. Trade-off: CloudFormation cannot replace a resource that
# has a fixed name, so renaming or changing the instance type later may need
# `cdk destroy` followed by `cdk deploy`.
MODEL_NAME = "qwen25-05b-chat"
ENDPOINT_CONFIG_NAME = "qwen25-05b-config"
ENDPOINT_NAME = "qwen25-05b-endpoint"

DEFAULT_INSTANCE_TYPE = "ml.m5.xlarge"
INSTANCE_COUNT = 1
# The container downloads the model from the Hugging Face Hub at start-up, so give
# it 10 minutes before SageMaker decides the health check has failed.
STARTUP_TIMEOUT_SECONDS = 600


class QwenEndpointStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        instance_type: str = DEFAULT_INSTANCE_TYPE,
        role_arn: str | None = None,
        use_full_access_policy: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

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
                environment={"HF_MODEL_ID": HF_MODEL_ID, "HF_TASK": HF_TASK},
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
        endpoint_config = sagemaker.CfnEndpointConfig(
            self,
            "EndpointConfig",
            endpoint_config_name=ENDPOINT_CONFIG_NAME,
            production_variants=[
                sagemaker.CfnEndpointConfig.ProductionVariantProperty(
                    variant_name="AllTraffic",
                    model_name=model.attr_model_name,
                    instance_type=instance_type,
                    initial_instance_count=INSTANCE_COUNT,
                    initial_variant_weight=1.0,
                    container_startup_health_check_timeout_in_seconds=STARTUP_TIMEOUT_SECONDS,
                )
            ],
        )

        # 3) Endpoint: the running service. Billing starts when this is created.
        endpoint = sagemaker.CfnEndpoint(
            self,
            "Endpoint",
            endpoint_name=ENDPOINT_NAME,
            endpoint_config_name=endpoint_config.attr_endpoint_config_name,
        )

        CfnOutput(self, "EndpointName", value=endpoint.attr_endpoint_name)
        CfnOutput(
            self,
            "InvokeHint",
            value=(
                "aws sagemaker-runtime invoke-endpoint --region us-east-1 "
                f"--endpoint-name {ENDPOINT_NAME} --content-type application/json "
                "--body fileb://payload.json out.json"
            ),
        )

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
            description="Execution role for the Qwen SageMaker endpoint (CDK-managed)",
        )

        if use_full_access_policy:
            # Fallback if the narrow policy below is not enough to start the endpoint
            # (this is what the console build used). Broad: fine for a learning account.
            role.add_managed_policy(
                iam.ManagedPolicy.from_aws_managed_policy_name("AmazonSageMakerFullAccess")
            )
            return role.role_arn, role

        # Narrow policy: only what the container needs to start and log.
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
