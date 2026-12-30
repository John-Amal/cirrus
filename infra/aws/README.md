# ERA5 ingestion on AWS

```
WeatherBench 2 ERA5 (Google Cloud) --> Batch job on Fargate --> Zarr store on S3
                                          |  retries, resumes
                                          +--> logs (CloudWatch)
                                          +--> email on final failure (EventBridge, SNS)
```

Everything is defined in Terraform. Compute is only used while a job runs.

## Before you start

AWS CLI v2, Terraform and Docker installed, and the CLI signed in
(`aws sts get-caller-identity` should print your account).

All commands run from the repository root.

## 1. Create the infrastructure

```bash
export AWS_REGION=eu-central-1
terraform -chdir=infra/aws init
terraform -chdir=infra/aws validate
terraform -chdir=infra/aws apply -var alert_email=YOU@example.com
```

Read the plan before typing `yes`. Then confirm the subscription email from
AWS; alerts are not delivered until you do. On an Intel machine add
`-var cpu_architecture=X86_64`.

```bash
BUCKET=$(terraform -chdir=infra/aws output -raw bucket)
IMAGE=$(terraform -chdir=infra/aws output -raw image)
QUEUE=$(terraform -chdir=infra/aws output -raw queue)
JOB=$(terraform -chdir=infra/aws output -raw job_definition)
LOGS=$(terraform -chdir=infra/aws output -raw log_group)
```

## 2. Try it from your own machine

```bash
pip install -e ".[aws]"
cirrus ingest --config configs/data/era5_test_month.yaml \
  --output s3://$BUCKET/laptop_test.zarr
aws s3 ls s3://$BUCKET/laptop_test.zarr/
```

## 3. Push the image

```bash
aws ecr get-login-password | docker login --username AWS --password-stdin ${IMAGE%%/*}
docker build -f Dockerfile.ingest -t $IMAGE .
docker push $IMAGE
```

## 4. Run it on Batch

```bash
submit() {
  aws batch submit-job --job-name era5 --job-queue $QUEUE --job-definition $JOB \
    --parameters config=configs/data/era5_aws.yaml,output=s3://$BUCKET/era5.zarr \
    --query jobId --output text
}
ID=$(submit)
aws logs tail $LOGS --follow
```

## 5. Prove that it recovers

Submit to a fresh store, stop the job once the log shows the first year is
done, then submit the same thing again:

```bash
aws s3 rm --recursive --quiet s3://$BUCKET/era5.zarr
ID=$(submit)
aws logs tail $LOGS --follow
```

Wait for the line starting `2010:`, press Ctrl-C, then:

```bash
aws batch terminate-job --job-id $ID --reason "recovery test"
aws batch describe-jobs --jobs $ID --query "jobs[0].status"
```

Wait until the status is `FAILED` before resubmitting: the store supports one
writer at a time. The failure email should arrive as well.

```bash
ID=$(submit)
aws logs tail $LOGS --follow
```

The log should say `resuming: store already holds data up to ...`.

## 6. Choose the chunk layout

```bash
python scripts/benchmark_chunks.py s3://$BUCKET/era5.zarr s3://$BUCKET/bench
```

Results depend on where you run it; from a laptop, the network dominates.
Record the location with the numbers.

## Clean up

```bash
terraform -chdir=infra/aws destroy -var alert_email=YOU@example.com
```

This deletes the bucket and its data.

## Design notes

- **Batch, not Lambda.** Lambda stops after 15 minutes; a long ingest does not fit.
- **Crash safety.** A Zarr append writes many objects and is not atomic. The
  store carries a commit marker, and a rerun cuts back to it. Icechunk offers
  real transactions and would be the better choice with several writers.
- **What this does not cover.** The source is a fixed archive, so there is no
  schedule, no late data and no revised values.
