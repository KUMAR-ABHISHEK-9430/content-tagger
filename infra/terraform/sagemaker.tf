# Same service as the Lambda, on a SageMaker serverless endpoint. Only for the comparison:
# enable_serverless = true, measure, then false to destroy it. The repo stays (empty costs nothing).

resource "aws_ecr_repository" "sm" {
  name                 = "content-tagger-sagemaker"
  image_tag_mutability = "MUTABLE"
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "sm" {
  repository = aws_ecr_repository.sm.name
  policy     = aws_ecr_lifecycle_policy.api.policy
}

data "aws_iam_policy_document" "sm_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sm" {
  count              = var.enable_serverless ? 1 : 0
  name               = "content-tagger-sagemaker"
  assume_role_policy = data.aws_iam_policy_document.sm_assume.json
}

data "aws_iam_policy_document" "sm" {
  statement {
    sid       = "PullImage"
    actions   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
    resources = [aws_ecr_repository.sm.arn]
  }
  statement {
    sid       = "EcrToken"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"]
  }
  statement {
    sid       = "ReadModel"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.main.arn}/models/*"]
  }
  statement {
    sid = "Logs"
    actions = [
      "logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"
    ]
    resources = ["arn:aws:logs:${var.region}:${data.aws_caller_identity.me.account_id}:log-group:/aws/sagemaker/*"]
  }
  statement {
    sid       = "Metrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "sm" {
  count  = var.enable_serverless ? 1 : 0
  role   = aws_iam_role.sm[0].id
  policy = data.aws_iam_policy_document.sm.json
}

resource "aws_sagemaker_model" "api" {
  count              = var.enable_serverless ? 1 : 0
  name               = "content-tagger-api"
  execution_role_arn = aws_iam_role.sm[0].arn

  primary_container {
    image = "${aws_ecr_repository.sm.repository_url}:${var.image_tag}"
    environment = {
      TAGGER__AWS__BUCKET        = aws_s3_bucket.main.id
      TAGGER__AWS__REGION        = var.region
      TAGGER__SERVE__LLM_BACKEND = "null"
    }
  }

  depends_on = [aws_iam_role_policy.sm]
}

resource "aws_sagemaker_endpoint_configuration" "api" {
  count = var.enable_serverless ? 1 : 0
  name  = "content-tagger-api"

  production_variants {
    variant_name = "main"
    model_name   = aws_sagemaker_model.api[0].name
    serverless_config {
      memory_size_in_mb = var.serverless_memory_mb
      max_concurrency   = 1
    }
  }
}

resource "aws_sagemaker_endpoint" "api" {
  count                = var.enable_serverless ? 1 : 0
  name                 = "content-tagger-api"
  endpoint_config_name = aws_sagemaker_endpoint_configuration.api[0].name
}
