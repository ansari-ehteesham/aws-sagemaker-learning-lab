# What is new in the GPU stack compared with the CPU stack

You already have a CDK stack for the small Qwen model on a CPU (`infra/cdk/`). The MedGemma stack (`infra/cdk-medgemma2/`) is a separate project with the same three building blocks: Model, Endpoint config, Endpoint. Five things change.

1. **A GPU instance.** `ml.g5.xlarge` has an NVIDIA A10G with 24 GB of memory. MedGemma 2 E4B has about 8B parameters in total, which is about 16 GB in bf16, so it needs a 24 GB card. Cost: about $1.4 an hour on g5, against cents for the CPU endpoint. Forgetting to delete it hurts more.
2. **An inference AMI.** The vLLM image is built for CUDA 13. SageMaker's default GPU machine image has an older driver, so the endpoint config sets `InferenceAmiVersion = al2023-ami-sagemaker-inference-gpu-4-1`. The console has no field for this; CDK does, which is one reason to use code.
3. **A secret.** The model is gated on Hugging Face, so the container needs a token. It must never be in git. The stack reads it from AWS Secrets Manager at deploy time. Caveat: SageMaker still stores it as an environment variable on the model, so treat the token as short-lived and revoke it when you finish.
4. **Longer waits.** About 15 GB of weights download and load at start-up, so the startup health check timeout is 900 seconds (the Qwen stack used 600) and a deploy takes 15 to 30 minutes.
5. **Two vLLM fix variables.** `VLLM_USE_V2_MODEL_RUNNER=0` and `SM_VLLM_KV_TRANSFER_CONFIG=false` stop vLLM 0.28 crashing on Gemma 4 style layers. We found them by reading the container logs, which is a normal part of GPU work.

Isolation: separate folder, stack name and resource names (`medgemma2-cdk-*`), so the Qwen stack is never touched.

Capacity tip: g6 sometimes has no free machines (`InsufficientInstanceCapacity`). g5 worked, so it is the default.
