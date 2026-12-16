output "bucket" {
  value = aws_s3_bucket.main.id
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "api_url" {
  value = aws_lambda_function_url.api.function_url
}

output "sm_ecr_repository_url" {
  value = aws_ecr_repository.sm.repository_url
}

output "sm_endpoint_name" {
  value = var.enable_serverless ? aws_sagemaker_endpoint.api[0].name : null
}
