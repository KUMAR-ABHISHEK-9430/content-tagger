data "aws_caller_identity" "me" {}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/content-tagger-api"
  retention_in_days = 14
}

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "api" {
  name               = "content-tagger-api"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

data "aws_iam_policy_document" "api" {
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.api.arn}:*"]
  }
  statement {
    sid       = "ReadModel"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.main.arn}/models/*", "${aws_s3_bucket.main.arn}/index/*"]
  }
  dynamic "statement" {
    for_each = var.llm_backend == "" ? [] : [1]
    content {
      sid       = "CallLLM"
      actions   = ["bedrock:InvokeModel"]
      resources = ["arn:aws:bedrock:${var.region}::foundation-model/${var.llm_model_id}"]
    }
  }
}

resource "aws_iam_role_policy" "api" {
  role   = aws_iam_role.api.id
  policy = data.aws_iam_policy_document.api.json
}

resource "aws_lambda_function" "api" {
  function_name = "content-tagger-api"
  role          = aws_iam_role.api.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
  memory_size   = var.lambda_memory_mb
  timeout       = 30
  architectures = ["x86_64"]

  environment {
    variables = {
      TAGGER__AWS__BUCKET        = aws_s3_bucket.main.id
      TAGGER__AWS__REGION        = var.region
      TAGGER__SERVE__LLM_BACKEND = var.llm_backend == "" ? "null" : var.llm_backend
    }
  }

  depends_on = [aws_cloudwatch_log_group.api, aws_iam_role_policy.api]
}

resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.api.function_name
  authorization_type = "AWS_IAM"
}
