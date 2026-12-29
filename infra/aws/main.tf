# ERA5 ingestion on AWS: a container on Batch (Fargate) that writes to S3,
# retries on failure, and sends an email when it finally gives up.
# Nothing runs, or costs compute, until a job is submitted.

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.80"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { project = var.name }
  }
}

# --- Storage -----------------------------------------------------------------

resource "aws_s3_bucket" "data" {
  bucket_prefix = "${var.name}-data-"
  # The data can be downloaded again, so `terraform destroy` may delete it.
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_lifecycle_configuration" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    id     = "expire-benchmarks"
    status = "Enabled"
    filter {
      prefix = "bench/"
    }
    expiration {
      days = 7
    }
  }
}

resource "aws_ecr_repository" "ingest" {
  name         = "${var.name}-ingest"
  force_delete = true
}

# --- Permissions -------------------------------------------------------------
# Two roles: one lets AWS start the container, the other is what the code
# inside it may do. The second can touch this bucket and nothing else.

data "aws_iam_policy_document" "ecs_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "execution" {
  name_prefix        = "${var.name}-exec-"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

resource "aws_iam_role_policy_attachment" "execution" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_iam_role" "job" {
  name_prefix        = "${var.name}-job-"
  assume_role_policy = data.aws_iam_policy_document.ecs_assume.json
}

data "aws_iam_policy_document" "job" {
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.data.arn]
  }
  statement {
    actions   = ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"]
    resources = ["${aws_s3_bucket.data.arn}/*"]
  }
}

resource "aws_iam_role_policy" "job" {
  name_prefix = "bucket-"
  role        = aws_iam_role.job.id
  policy      = data.aws_iam_policy_document.job.json
}

# --- Network -----------------------------------------------------------------
# The default VPC with a public address: the job must reach Google Cloud
# Storage, and a NAT gateway would cost more than everything else here.

data "aws_vpc" "default" {
  default = true
}

data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}

resource "aws_security_group" "job" {
  name_prefix = "${var.name}-job-"
  description = "Outbound only"
  vpc_id      = data.aws_vpc.default.id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# --- Compute -----------------------------------------------------------------

resource "aws_cloudwatch_log_group" "ingest" {
  name              = "/${var.name}/ingest"
  retention_in_days = 14
}

resource "aws_batch_compute_environment" "fargate" {
  compute_environment_name = "${var.name}-fargate"
  type                     = "MANAGED"

  compute_resources {
    type               = "FARGATE"
    max_vcpus          = 2
    subnets            = data.aws_subnets.default.ids
    security_group_ids = [aws_security_group.job.id]
  }
}

resource "aws_batch_job_queue" "ingest" {
  name     = "${var.name}-ingest"
  state    = "ENABLED"
  priority = 1

  compute_environment_order {
    order               = 1
    compute_environment = aws_batch_compute_environment.fargate.arn
  }
}

resource "aws_batch_job_definition" "ingest" {
  name                  = "${var.name}-ingest"
  type                  = "container"
  platform_capabilities = ["FARGATE"]

  # Defaults; override per run with `aws batch submit-job --parameters`.
  parameters = {
    config = "configs/data/era5_test_month.yaml"
    output = "s3://${aws_s3_bucket.data.id}/era5_test_month.zarr"
  }

  container_properties = jsonencode({
    image            = "${aws_ecr_repository.ingest.repository_url}:latest"
    command          = ["--config", "Ref::config", "--output", "Ref::output"]
    executionRoleArn = aws_iam_role.execution.arn
    jobRoleArn       = aws_iam_role.job.arn
    resourceRequirements = [
      { type = "VCPU", value = "1" },
      { type = "MEMORY", value = "4096" },
    ]
    networkConfiguration = { assignPublicIp = "ENABLED" }
    runtimePlatform = {
      operatingSystemFamily = "LINUX"
      cpuArchitecture       = var.cpu_architecture
    }
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.ingest.name
        "awslogs-region"        = var.region
        "awslogs-stream-prefix" = "ingest"
      }
    }
  })

  # Safe to retry blindly: ingestion resumes from its last committed year.
  retry_strategy {
    attempts = 3
  }

  timeout {
    attempt_duration_seconds = 7200
  }
}

# --- Alerts ------------------------------------------------------------------

resource "aws_sns_topic" "alerts" {
  name = "${var.name}-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alert_email
}

data "aws_iam_policy_document" "alerts" {
  statement {
    actions   = ["sns:Publish"]
    resources = [aws_sns_topic.alerts.arn]
    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }
  }
}

resource "aws_sns_topic_policy" "alerts" {
  arn    = aws_sns_topic.alerts.arn
  policy = data.aws_iam_policy_document.alerts.json
}

# A job reaches FAILED only after its last retry, so this does not fire for
# problems the retries already fixed.
resource "aws_cloudwatch_event_rule" "job_failed" {
  name = "${var.name}-job-failed"
  event_pattern = jsonencode({
    source        = ["aws.batch"]
    "detail-type" = ["Batch Job State Change"]
    detail = {
      status   = ["FAILED"]
      jobQueue = [aws_batch_job_queue.ingest.arn]
    }
  })
}

resource "aws_cloudwatch_event_target" "job_failed" {
  rule = aws_cloudwatch_event_rule.job_failed.name
  arn  = aws_sns_topic.alerts.arn

  # The target must not exist before the topic accepts events.
  depends_on = [aws_sns_topic_policy.alerts]
}

resource "aws_budgets_budget" "monthly" {
  name         = "${var.name}-monthly"
  budget_type  = "COST"
  limit_amount = var.monthly_budget_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 50
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.alert_email]
  }
}
