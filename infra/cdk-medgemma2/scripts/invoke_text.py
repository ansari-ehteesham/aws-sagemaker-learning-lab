#!/usr/bin/env python3
"""Text-only smoke test for the MedGemma 2 endpoint (run this before trying images).

Needs: boto3 >= 1.35 (it is in the dev group, so `uv run python scripts/invoke_text.py` works).

Settings come from environment variables, never from code:
    ENDPOINT_NAME  default medgemma2-cdk-endpoint
    AWS_REGION     default us-east-1
    AWS_PROFILE    optional; boto3 reads it itself
"""

import json
import os
import sys
import time

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

ENDPOINT_NAME = os.getenv("ENDPOINT_NAME", "medgemma2-cdk-endpoint")
REGION = os.getenv("AWS_REGION", "us-east-1")
MODEL_ID = "google/medgemma-2-E4B-it"
DISCLAIMER = "For education only. Not medical advice, not for diagnosis or treatment."

PAYLOAD = {
    "model": MODEL_ID,
    "max_tokens": 300,
    "temperature": 1.0,  # sampling values recommended on the model card
    "top_p": 0.95,
    "messages": [
        {
            "role": "user",
            "content": "In plain language, what is hypertension and why does it matter? "
            "This is for education only.",
        }
    ],
}


def main() -> int:
    session = boto3.Session(region_name=REGION)

    # Say clearly if the endpoint is not ready, instead of showing a raw API error.
    try:
        status = session.client("sagemaker").describe_endpoint(EndpointName=ENDPOINT_NAME)[
            "EndpointStatus"
        ]
    except (ClientError, BotoCoreError) as error:
        print(f"Could not look up endpoint '{ENDPOINT_NAME}' in {REGION}: {error}")
        print("Is it deployed? (`cdk deploy`), and is the right AWS_PROFILE set?")
        return 1
    if status != "InService":
        print(f"Endpoint '{ENDPOINT_NAME}' is {status}, not InService. Wait, or check the logs in")
        print(f"CloudWatch: /aws/sagemaker/Endpoints/{ENDPOINT_NAME}")
        return 1

    # Large first replies can take a while: allow 2 minutes.
    runtime = session.client("sagemaker-runtime", config=Config(read_timeout=120))
    started = time.perf_counter()
    try:
        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Body=json.dumps(PAYLOAD),
        )
    except (ClientError, BotoCoreError) as error:
        print(f"The endpoint call failed: {error}")
        return 1
    elapsed = time.perf_counter() - started

    body = json.loads(response["Body"].read())
    print(body["choices"][0]["message"]["content"].strip())
    print(f"\n[{elapsed:.1f} s]  {DISCLAIMER}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
