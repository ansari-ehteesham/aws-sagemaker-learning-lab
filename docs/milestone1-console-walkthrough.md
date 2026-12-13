# Milestone 1 walkthrough: from zero to a chatting model (and back to $0)

Starting point: nothing exists in AWS yet. Region for everything: **N. Virginia (us-east-1)**. Check the region name at the top right of the console before every step.
Legend: (verified) = seen in AWS docs by the author. (unverified) = expected from docs/experience, console wording may differ slightly; tell me what you see and I'll adjust.

Cost summary: parts A to D cost nothing. Billing starts in part E (the endpoint) and stops the moment you finish part H.

## A. Safety net first (5 min, free)
1. Billing and Cost Management > Budgets > Create budget > "Zero spend budget" or a monthly cost budget of $5 with your email. WHY: a forgotten endpoint is the number one beginner bill; this emails you early.
2. Billing > Bills later shows what you've used. Credits apply automatically.
Daily rule: before closing the laptop, open SageMaker AI > Inference > Endpoints and confirm the list is EMPTY.

## B. Create the IAM role (free)
Concept: SageMaker needs permission to act on your behalf (pull images, write logs). That permission bundle is an execution role.
1. IAM > Roles > Create role.
2. Trusted entity type: AWS service. Use case: SageMaker (choose "SageMaker - Execution" if offered). Next.
3. Attach `AmazonSageMakerFullAccess`. Next.
4. Role name `SageMakerLearningRole` > Create role.
Learning note: FullAccess is broad; fine for a personal learning account, not for production.

## C. Create the Model (free)
Concept: a Model = which container image + which model files/settings to run. No server runs yet.
1. SageMaker AI > Inference > Models > Create model.
2. Model name `qwen25-05b-chat`. IAM role: `SageMakerLearningRole`.
3. Container: choose to provide an inference image location (wording unverified), and enter this image URI:
   `763104351884.dkr.ecr.us-east-1.amazonaws.com/huggingface-pytorch-inference:2.6.0-transformers5.5.3-cpu-py312-ubuntu22.04`
   (This is the only Hugging Face PyTorch CPU inference image listed on the AWS Deep Learning Containers page https://aws.github.io/deep-learning-containers/reference/available_images/ when I checked. Verified it exists in the list; NOT verified that it runs Qwen2.5 correctly. If the endpoint fails, the CloudWatch log tells us why.)
4. Model artifacts: leave empty (no S3 file).
5. Environment variables (add two):
   - `HF_MODEL_ID` = `Qwen/Qwen2.5-0.5B-Instruct`
   - `HF_TASK` = `text-generation`
   WHY: the Hugging Face toolkit in the container downloads the model from the Hub at startup using HF_MODEL_ID, and HF_TASK picks the pipeline type.
6. Create model.

## D. Create the Endpoint configuration (free)
Concept: config = how big and where (instance type and count).
1. Inference > Endpoint configurations > Create.
2. Name `qwen25-05b-config`. Type: Provisioned (real-time), not serverless.
3. Production variant > Add model > `qwen25-05b-chat`. Edit the variant: instance type `ml.m5.xlarge`, count 1. Create.
If the instance type is refused or shows a quota of 0, stop and tell me; your quota is noted as 30 for ml.m5.xlarge endpoints.

## E. Create the Endpoint: BILLING STARTS HERE
Cost: ml.m5.xlarge x 1 instance, billed per hour while Creating and InService. Exact $/hr: look it up in the "Real-Time Inference" table at https://aws.amazon.com/sagemaker-ai/pricing/ (N. Virginia); I could not read the live price from here, so I won't guess. Plan: about 1 hour total.
1. Inference > Endpoints > Create endpoint. Name `qwen25-05b-endpoint`. Use an existing endpoint configuration > `qwen25-05b-config` > Create.
2. Wait for Creating to become InService (roughly 5 to 15 minutes, unverified).
3. If Failed: open the endpoint, read "Failure reason", then CloudWatch logs (part F). Then do cleanup (part H) so a broken endpoint doesn't linger.

## F. Read the logs
Endpoint page > Monitor > View logs. Log group `/aws/sagemaker/Endpoints/qwen25-05b-endpoint`, one stream per instance. Look for model loading and server start lines; filter out health checks with `-ping`. Screenshot for the portfolio.

## G. Chat with it
Two ways. Console-only first test: none exists for a plain endpoint in all console versions (unverified), so use the local app:
1. Create least-privilege invoke access (steps 5a to 5c in `milestone1-guide.md`: policy `InvokeQwenEndpointOnly`, IAM user `local-chat`, AWS CLI profile `sm-chat`). You type the keys into your own machine only; never share them in chat.
2. Run the chat app that Claude Code builds from `docs/specs/chat-app-spec.md`.

## H. CLEANUP: stop all costs (do this every time)
Do them in this order, then verify.
1. SageMaker AI > Inference > Endpoints > select `qwen25-05b-endpoint` > Actions > Delete. THIS stops the billing. Wait until it disappears from the list.
2. Inference > Endpoint configurations > delete `qwen25-05b-config`.
3. Inference > Models > delete `qwen25-05b-chat`.
4. Verify: Endpoints list is empty.
5. Optional hygiene: IAM > Users > `local-chat` > Security credentials > make the access key Inactive (or delete it) if you won't use it for days.
6. Next day: Billing > Bills to confirm charges are tiny. The role, IAM user and CloudWatch log group cost nothing meaningful to keep.
Notes: no notebooks or Studio apps are used in this milestone, so there is nothing else to switch off. If you ever open SageMaker Studio or a notebook instance, stop it when done, since those also bill while running.
