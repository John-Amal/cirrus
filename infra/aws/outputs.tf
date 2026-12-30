output "bucket" {
  value = aws_s3_bucket.data.id
}

output "image" {
  value = "${aws_ecr_repository.ingest.repository_url}:latest"
}

output "queue" {
  value = aws_batch_job_queue.ingest.name
}

output "job_definition" {
  value = aws_batch_job_definition.ingest.name
}

output "log_group" {
  value = aws_cloudwatch_log_group.ingest.name
}
