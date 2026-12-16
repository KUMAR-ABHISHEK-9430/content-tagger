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
  type    = number
  default = 2048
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
