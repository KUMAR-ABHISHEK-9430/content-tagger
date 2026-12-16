# SageMaker serverless image for the API comparison. Build from the repo root:
#   docker buildx build --platform linux/amd64 --provenance=false \
#     --output type=image,name=<repo>:latest,push=true,oci-mediatypes=false -f docker/sagemaker.Dockerfile .
# SageMaker rejects OCI manifests, hence oci-mediatypes=false (Lambda accepts both).
FROM python:3.12-slim

COPY docker/api-requirements.txt /tmp/req.txt
RUN pip install --no-cache-dir -r /tmp/req.txt boto3

WORKDIR /opt/app
COPY config config
COPY prompts prompts
COPY src src
# no thread cap: onnxruntime uses every vCPU the endpoint gets
ENV PYTHONPATH=/opt/app/src \
    TAGGER__SERVE__LLM_LOG=/tmp/llm_calls.jsonl

EXPOSE 8080
ENTRYPOINT ["python", "-m", "tagger.serve.sagemaker"]
