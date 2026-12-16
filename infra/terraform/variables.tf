variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "profile" {
  description = "AWS CLI profile; null in CI, where OIDC sets the credentials"
  type        = string
  default     = null
}

variable "bucket_name" {
  description = "Globally unique, e.g. content-tagger-<something of yours>"
  type        = string
}

variable "image_tag" {
  description = "Tag of the API image in ECR"
  type        = string
  default     = "latest"
}

variable "lambda_memory_mb" {
  description = "CPU grows with memory; 3008 was ~28% faster than 2048 for about the same cost"
  type        = number
  default     = 3008
}

variable "llm_backend" {
  description = "Key under llm.backends in settings.yaml; empty keeps the API on the first stage"
  type        = string
  default     = ""
}

variable "llm_model_id" {
  description = "Bedrock model id the Lambda may call; only used when llm_backend is set"
  type        = string
  default     = "openai.gpt-oss-20b-1:0"
}

variable "enable_serverless" {
  description = "SageMaker serverless endpoint for the latency comparison; turn off to destroy it"
  type        = bool
  default     = false
}

variable "serverless_memory_mb" {
  description = "1024-6144 in 1 GB steps; new accounts are capped at 3072 until a quota increase"
  type        = number
  default     = 3072
}
