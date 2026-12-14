"""Send one tiny Converse request to each candidate model and report what works.

    python scripts/bedrock_check.py

About 30 input and 5 output tokens per model: well under $0.001 in total.
"""

from __future__ import annotations

import os

import boto3
from botocore.exceptions import ClientError

CANDIDATES = [
    "openai.gpt-oss-20b-1:0",
    "google.gemma-3-12b-it",
    "mistral.ministral-3-8b-instruct",
    "qwen.qwen3-32b-v1:0",
    "anthropic.claude-3-haiku-20240307-v1:0",
    "apac.amazon.nova-lite-v1:0",
    "apac.amazon.nova-micro-v1:0",
]


def main() -> None:
    region = os.environ.get("AWS_DEFAULT_REGION", "ap-south-1")
    client = boto3.client("bedrock-runtime", region_name=region)
    msg = [{"role": "user", "content": [{"text": "Reply with the single word: ok"}]}]
    for model in CANDIDATES:
        try:
            r = client.converse(modelId=model, messages=msg, inferenceConfig={"maxTokens": 10})
            u = r["usage"]
            print(f"OK    {model:<42} in={u['inputTokens']} out={u['outputTokens']}")
        except ClientError as e:
            err = e.response["Error"]
            print(f"FAIL  {model:<42} {err['Code']}: {err['Message'][:90]}")


if __name__ == "__main__":
    main()
