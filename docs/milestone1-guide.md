# Milestone 1: Deploy a small LLM on SageMaker, read its logs, chat from your laptop

Region: us-east-1. Model: Qwen/Qwen2.5-0.5B-Instruct. Instance: ml.m5.xlarge (CPU).
Status legend: (verified) = seen in AWS/HF docs or your screenshots. (unverified) = expected, not tested by me.

## Start here
Nothing exists in AWS yet. Do steps A to D of `milestone1-console-walkthrough.md` first (budget alert, IAM role `SageMakerLearningRole`, model `qwen25-05b-chat`). This guide then covers the endpoint, logs, access and cleanup in more detail.

## Step 3: Endpoint configuration (costs nothing yet)
Console: SageMaker AI > Inference > Endpoint configurations > Create.
- Name: `qwen25-05b-config`
- Type of endpoint: Provisioned, real-time (not serverless: serverless has memory/cold-start limits and we want to see the normal flow).
- Production variant > Add model > pick `qwen25-05b-chat`.
- Edit the variant: instance type `ml.m5.xlarge`, initial instance count 1. Leave the rest default.
- Create endpoint configuration.
WHY: a Model says WHAT to run. The config says WHERE and HOW BIG (instance type, count). Keeping them separate lets you later swap the model or resize without redoing the other half. The "variant" (named AllTraffic) is what lets AWS split traffic between several models for A/B tests.

## Step 4: Create the endpoint (BILLING STARTS HERE)
Cost: ml.m5.xlarge, 1 instance, billed per hour while status is InService, plus the minutes it spends Creating. Check the exact $/hr in the Real-Time Inference table on https://aws.amazon.com/sagemaker-ai/pricing/ (N. Virginia). Plan: about 1 hour total, then delete.
Console: Inference > Endpoints > Create endpoint.
- Name: `qwen25-05b-endpoint`
- Choose "Use an existing endpoint configuration" > `qwen25-05b-config` > Create.
- Status goes Creating > InService. Expect roughly 5-10 minutes (unverified). Behind the scenes SageMaker starts a VM, pulls the container image, the container downloads the model from Hugging Face, and the HTTP server comes up on port 8080. SageMaker pings /ping; when it answers, status becomes InService.
- If it ends in Failed, open the endpoint page: the "Failure reason" and the CloudWatch logs (next section) tell you why. Common causes: Free plan blocks the instance type, wrong image tag, container ran out of memory.

## Where the logs live (CloudWatch)
Logs are written automatically; the execution role is what allows it.
1. Endpoint page > scroll to "Monitor" > "View logs" (or open CloudWatch > Logs > Log groups directly).
2. Log group name: `/aws/sagemaker/Endpoints/qwen25-05b-endpoint`.
3. Inside is one log stream per instance and variant, named like `AllTraffic/i-0abc...`.
4. Read them like this:
   - Startup: lines from the HF toolkit and model server (loading model, "Started server"). If startup fails, the error is here.
   - Requests: each invoke shows up as the container handles it. Errors from your payload (bad JSON, wrong fields) appear here as Python tracebacks.
   - /ping health checks appear every few seconds; ignore them (use the filter box: `-ping`).
   - Tip: use "Live tail" or the "Start tailing" button while you send a request from your laptop to watch it arrive.
Metrics (CloudWatch > Metrics > All metrics):
- Namespace `AWS/SageMaker`, dimensions EndpointName + VariantName: Invocations, ModelLatency (time inside your container, microseconds), OverheadLatency, Invocation4XXErrors, Invocation5XXErrors.
- Namespace `/aws/sagemaker/Endpoints`: CPUUtilization, MemoryUtilization (per instance). Watch memory: 0.5B should fit easily in 16 GB.
Portfolio tip: screenshot the startup logs and a latency graph after a few requests.

## Step 5: Let your laptop call the endpoint safely
Concept: the endpoint is NOT a public URL. Every call must be signed (SigV4) with AWS credentials. So your laptop needs credentials that can do one thing only: invoke this endpoint. You create them in the console and type them into your own machine. Never paste keys here or into chat.

5a. Create a least-privilege IAM policy
IAM > Policies > Create policy > JSON:
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "sagemaker:InvokeEndpoint",
    "Resource": "arn:aws:sagemaker:us-east-1:<YOUR_ACCOUNT_ID>:endpoint/qwen25-05b-endpoint"
  }]
}
Name it `InvokeQwenEndpointOnly`.
WHY: if the key ever leaks, the worst case is someone chatting with a tiny model, not deleting your account's resources.

5b. Create an IAM user
IAM > Users > Create user `local-chat` (no console access) > attach `InvokeQwenEndpointOnly` > Create.
Open the user > Security credentials > Create access key > use case "Command Line Interface (CLI)" > create. Keep the page open until you've entered the key locally, then close it. You cannot see the secret again.
(Newer alternative: `aws login`, which signs the CLI in with your browser session and avoids long-lived keys. That needs a recent AWS CLI v2 and your console user's permissions, so it's broader than the least-privilege user. Unverified for your setup; the IAM user is the simple, safe default for learning.)

5c. Configure your laptop
Install AWS CLI v2 (https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html), then in your terminal:
  aws configure --profile sm-chat
and type the access key, secret, region `us-east-1`, output `json` yourself.
Check who you are: `aws sts get-caller-identity --profile sm-chat` should show user `local-chat`. (This call works with any valid key, so it proves the key works, not that permissions are right.)

5d. First test with the CLI
  aws sagemaker-runtime invoke-endpoint --profile sm-chat --region us-east-1 \
    --endpoint-name qwen25-05b-endpoint --content-type application/json \
    --cli-binary-format raw-in-base64-out \
    --body '{"inputs":"What is Amazon SageMaker?","parameters":{"max_new_tokens":100}}' out.json
  cat out.json
(On Windows PowerShell, quoting JSON is awkward; use the Python script below instead.)

5e. Reusable Python chat function
Needs: Python 3.9+, `pip install boto3` (boto3 1.34 or newer; any recent version works).
File `sagemaker_chat.py`:

import json
import boto3

ENDPOINT = "qwen25-05b-endpoint"
_rt = boto3.Session(profile_name="sm-chat", region_name="us-east-1").client("sagemaker-runtime")

def chat(messages, max_new_tokens=256, temperature=0.7):
    """messages = [{"role": "user", "content": "Hi"}, ...]. Returns the reply text."""
    payload = {
        "inputs": messages,
        "parameters": {"max_new_tokens": max_new_tokens, "temperature": temperature, "do_sample": True},
    }
    resp = _rt.invoke_endpoint(
        EndpointName=ENDPOINT,
        ContentType="application/json",
        Body=json.dumps(payload),
    )
    out = json.loads(resp["Body"].read())
    gen = out[0]["generated_text"]
    # chat-style input returns the whole conversation; plain-string input returns a string
    return gen[-1]["content"] if isinstance(gen, list) else gen

if __name__ == "__main__":
    history = []
    while True:
        user = input("you> ")
        if user in ("exit", "quit"):
            break
        history.append({"role": "user", "content": user})
        reply = chat(history)
        history.append({"role": "assistant", "content": reply})
        print("bot>", reply)

Run: `python sagemaker_chat.py`
Notes:
- The message-list input format relies on the transformers text-generation pipeline accepting chat messages (supported in the 4.51 container, but I have NOT tested it end to end). If you get an error, tell me what the CloudWatch log says; the fallback is to send a plain string prompt.
- This `chat()` function is the one thing any chat UI needs to import. The UI thread can plug into it.
- Conversation memory is just the `history` list you resend each time; the endpoint itself remembers nothing. That's an important LLM-serving concept.
- A 0.5B model on 4 CPUs will be slowish (seconds per reply) and not very smart. That's expected; the goal is the plumbing.

## Troubleshooting map
- AccessDeniedException on invoke: policy ARN doesn't match the endpoint name/region.
- ValidationError "Endpoint ... not found": wrong name or region, or endpoint isn't InService.
- ModelError 400/500: your payload didn't fit the container; read the CloudWatch log stream.
- Timeout: CPU generation is slow; lower max_new_tokens.

## CLEANUP (do this when you finish, every time)
Order matters little, but do all four:
1. SageMaker AI > Endpoints > select `qwen25-05b-endpoint` > Actions > Delete. THIS stops the billing.
2. Endpoint configurations > delete `qwen25-05b-config`.
3. Models > delete `qwen25-05b-chat`.
4. Verify Endpoints list is empty. (Studio apps and notebooks: we haven't started any; stop them if you ever do.)
Optional: deactivate/delete the `local-chat` access key if you won't use it for a while. Log groups cost almost nothing but can be deleted in CloudWatch.
Free-tier/credit check next day: Billing > Bills / Cost Explorer.
