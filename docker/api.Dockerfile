# Lambda image for the real-time API. Build from the repo root:
#   docker build -f docker/api.Dockerfile -t content-tagger-api .
# 3.12 base: Amazon Linux 2023, new enough glibc for current numpy/onnxruntime wheels
ARG BASE=public.ecr.aws/lambda/python:3.12
FROM ${BASE}

COPY docker/api-requirements.txt /tmp/req.txt
RUN pip install --no-cache-dir -r /tmp/req.txt

COPY config ${LAMBDA_TASK_ROOT}/config
COPY prompts ${LAMBDA_TASK_ROOT}/prompts
COPY src ${LAMBDA_TASK_ROOT}/src
ENV PYTHONPATH=${LAMBDA_TASK_ROOT}/src \
    TAGGER__SERVE__LLM_LOG=/tmp/llm_calls.jsonl \
    OMP_NUM_THREADS=2

CMD ["tagger.serve.app.handler"]
