# PropVal Analytics - End-to-End MLOps Pipeline

End-to-end MLOps pipeline for California Housing median house value prediction covering automated Airflow orchestration, containerized FastAPI serving with a Streamlit frontend, and AWS Free Tier cloud deployment (SageMaker Serverless, EC2, and Lambda).

## Architecture Overview

```text
Milestone 1 (Orchestration - Astro Airflow 3)
  data/*.csv -> DAG 1 (Retrain, Evaluate, Promote v1.0.0 -> v2.0.0) -> artifacts/champion/
             -> DAG 2 (6-Hour Batch Scoring & Monitoring Stats)     -> artifacts/predictions/, artifacts/batch_stats.json

Milestone 2 (Local Serving & Containerization)
  Streamlit UI (:8501) / test_client.py -> FastAPI Backend (:8000 / Docker propval-api:1.0) -> Champion HistGB v2.0.0

Milestone 3 (AWS Cloud Deployment - ap-southeast-2)
  Client -> AWS Lambda Function URL (Edge Validation) -> EC2 t3.micro Docker FastAPI (IAM Role) -> SageMaker Serverless Endpoint
```

## Repository Structure

```text
propval-mlops/
├── app/
│   ├── main.py                      # FastAPI service (local & sagemaker inference modes)
│   └── schemas.py                   # Pydantic v2 request/response schemas & bounds
├── aws/
│   ├── sagemaker_train.py           # HistGB training & SageMaker inference handlers
│   └── lambda_function.py           # Stdlib-only AWS Lambda edge validation & proxy
├── client/
│   └── test_client.py               # Automated 9-check API verification script
├── dags/
│   ├── retrain_and_promote_pipeline.py  # DAG 1: Daily retrain & champion-challenger promotion
│   └── batch_scoring_pipeline.py        # DAG 2: 6-hour batch inference & monitoring stats
├── frontend/
│   └── app.py                       # Slim Streamlit UI (HTTP-only via httpx)
├── include/ml/                      # Dataset split, training, and evaluation modules
├── Dockerfile                       # Astro Airflow runtime image (runtime:3.1)
├── Dockerfile.backend               # Non-root Python 3.11.9-slim FastAPI image
├── docker-compose.override.yml      # Local data/ and artifacts/ mounts for Astro
├── requirements-backend.txt         # Pinned FastAPI container dependencies
├── requirements-app.txt             # Pinned local app & frontend dependencies
├── requirements.txt                 # Astro Airflow Python dependencies
└── .env.example                     # Configuration template (no secrets committed)
```

## Prerequisites & Local Setup

* Python 3.11.9
* Docker Desktop (WSL 2 on Windows)
* Astronomer Astro CLI (`1.48.0`)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements-app.txt
```

Generate the four deterministic California Housing dataset splits (`random_state=42`: `baseline_train.csv`, `new_batch.csv`, `eval_holdout.csv`, `incoming_scoring.csv`) and train the baseline Ridge model (`Champion v1.0.0`) using the scripts in `include/ml/`.

## Milestone 1: Airflow Orchestration (Astro)

Start the local Airflow 3 environment:

```bash
astro dev start
```

* **DAG 1 (`retrain_and_promote_pipeline`)**: Runs on `@daily` (`catchup=False`, `retries=2`). Merges `baseline_train.csv` and `new_batch.csv` (16,512 rows), validates schema and bounds, trains `RandomForestRegressor` and `HistGradientBoostingRegressor` in parallel, evaluates both on `eval_holdout.csv` (2,064 rows), and promotes the best challenger only if `R2 >= 0.78` and `delta_R2 >= 0.005`.
* **DAG 2 (`batch_scoring_pipeline`)**: Runs on `0 */6 * * *` (`catchup=False`, `retries=2`, `retry_delay=15s`). Checks model and CSV inputs, runs batch inference on `incoming_scoring.csv`, and fans out in parallel to save timestamped predictions under `artifacts/predictions/` and monitoring metrics in `artifacts/batch_stats.json`.

### Model Benchmark (`eval_holdout.csv`, `random_state=42`)

| Model | RMSE | MAE | R2 | Promotion Decision |
| --- | --- | --- | --- | --- |
| Champion v1.0.0 (Ridge Baseline) | 0.7222 | 0.5281 | 0.6165 | Archived (replaced by v2.0.0) |
| Model A (RandomForestRegressor) | 0.4839 | 0.3211 | 0.8279 | Not promoted (HistGB scored higher) |
| Model B (HistGradientBoostingRegressor) | 0.4483 | 0.2968 | 0.8522 | Promoted to Champion v2.0.0 (+0.2357 R2) |

## Milestone 2: FastAPI Serving, Streamlit UI & Docker

### Run Locally

```bash
# Terminal 1: FastAPI backend (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Streamlit frontend (UI at http://localhost:8501)
streamlit run frontend/app.py

# Terminal 3: Automated 9-check verification suite
python client/test_client.py --base-url http://127.0.0.1:8000
```

Implemented endpoints: `GET /health`, `POST /predict`, `POST /predict/batch` (1 to 50 records), `GET /model/info`, `GET /stats`, and `POST /model/reload`.

### Build & Run Backend Container

```bash
docker build -f Dockerfile.backend -t propval-api:1.0 .
docker run -d --name propval-api -p 8000:8000 propval-api:1.0
```

## Milestone 3: AWS Cloud Deployment (`ap-southeast-2`)

1. **Amazon SageMaker AI (`aws/sagemaker_train.py`)**: Trained the winning HistGB pipeline inside a SageMaker Notebook (`ml.t3.medium`), packaged `model.tar.gz` to S3, and deployed a Serverless Inference Endpoint (`propval-housing-serverless`, Scikit-Learn `1.2-1`, 2048 MB memory, `max_concurrency=2`).
2. **Amazon EC2 (`t3.micro`, Amazon Linux 2023)**: Built and ran `propval-api:1.0` on port `8000` with an attached IAM instance profile (`propval-ec2-sagemaker-role`) so `boto3` invokes SageMaker without hardcoded credentials:

```bash
docker run -d --name propval-api -p 8000:8000 \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=propval-housing-serverless \
  -e AWS_REGION=ap-southeast-2 \
  -e AWS_DEFAULT_REGION=ap-southeast-2 \
  propval-api:1.0
```

3. **AWS Lambda (`aws/lambda_function.py`)**: Deployed a zero-dependency stdlib proxy (`propval-predict-proxy`) with a Lambda Function URL (`EC2_API_URL` configured via environment variable, 30s timeout). Validates all 8 California Housing features at the edge (rejecting invalid payloads with HTTP 400 before reaching EC2) and logs structured summaries to CloudWatch.

### End-to-End Latency Comparison

| Deployment Path | Cold / First Request (ms) | Warm Request (ms) | Notes |
| --- | --- | --- | --- |
| Local FastAPI | 24.41 | 15.64 | In-memory HistGB v2.0.0 on localhost |
| EC2 FastAPI (Local Mode) | 271.96 | 198.18 | Steady ~200 ms RTT to `ap-southeast-2`, no cold start |
| EC2 FastAPI -> SageMaker Serverless | 7,938.62 | 243.50 | Direct `boto3` baseline: 944.62 ms cold / 49.49 ms warm |
| Lambda Function URL -> EC2 | 9,344.05 (7,132.30 Lambda) | 2,637.32 (746.09 Lambda) | Invalid HTTP 400 rejected at Lambda edge in 1.60 ms |

### Environment Variables

See `.env.example` for all supported variables:

* `INFERENCE_MODE`: `local` (default) or `sagemaker`
* `SAGEMAKER_ENDPOINT_NAME`: Target SageMaker endpoint name (used when `INFERENCE_MODE=sagemaker`)
* `AWS_REGION`: AWS region (e.g., `ap-southeast-2`)
* `API_BASE_URL`: Backend URL used by `frontend/app.py` (default `http://127.0.0.1:8000`)
* `EC2_API_URL`: EC2 FastAPI base URL configured in AWS Lambda

### AWS Cost Teardown

After verification, all cloud resources were torn down (`propval-housing-serverless` endpoint deleted, SageMaker notebook stopped, Lambda Function URL deleted, and EC2 `t3.micro` instance terminated) so no billable resources remain running.
