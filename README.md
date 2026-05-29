# IEEE CIS Fraud Detection MLOps Pipeline

A complete end-to-end fraud detection MLOps project built around the IEEE CIS Fraud Detection dataset. This repository includes data processing, model training, cost-sensitive fraud detection, explainability, monitoring, inference API deployment, and Kubeflow pipeline orchestration.

## 🚀 Project Summary

This project demonstrates a production-ready MLOps workflow for fraud detection with:

- Data ingestion, cleaning, feature engineering, and imbalance handling
- Multiple model strategies: XGBoost, LightGBM, and hybrid Random Forest + Logistic Regression
- Cost-sensitive model training and evaluation for fraud detection
- FastAPI inference service with Prometheus metrics
- Docker-based deployment and monitoring stack (`Prometheus`, `Grafana`, `Alertmanager`)
- Kubeflow pipeline orchestration for end-to-end ML workflow
- CI/CD pipeline configured via GitHub Actions

## 📁 Repository Structure

- `data/` — raw dataset files, preprocessing, feature selection, and sampled versions
- `models/` — model training scripts and serialized model artifacts
- `monitoring/` — inference API, Prometheus config, drift/retraining scaffold
- `pipelines/` — Kubeflow pipeline definitions and Kubernetes deployment config
- `explainability/` — SHAP explainability analysis scripts
- `outputs/` — generated reports, metrics, and evaluation artifacts
- `tests/` — validation and unit tests
- `cicd/` — GitHub Actions CI/CD workflow

## ✅ Key Features

- Advanced data cleaning and missing value handling
- High-cardinality categorical encoding with target encoding
- SMOTE and undersampling imbalance strategies
- Cost-sensitive model training for fraud penalties
- Model evaluation with precision, recall, F1, AUC-ROC, and confusion matrices
- FastAPI inference endpoint with request/health routes
- Prometheus metrics for latency, request rate, prediction counts, and model performance
- Docker Compose stack for local monitoring and API deployment
- GitHub Actions workflow for CI, Docker build, and deployment automation

## 🧰 Tech Stack

- Python 3.10
- scikit-learn, XGBoost, LightGBM
- pandas, numpy, category-encoders, imbalanced-learn
- FastAPI, uvicorn
- Prometheus, Grafana, Alertmanager
- Kubeflow Pipelines
- MLflow
- GitHub Actions

## 🚀 Getting Started

### 1. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Prepare the data

This repository expects the IEEE CIS dataset files in `data/`:

- `train_transaction.csv`
- `train_identity.csv`

If the files are not present, download them from the original source and place them in `data/`.

### 3. Train models and evaluate

Run training scripts from `models/` or use the pipeline code to generate model artifacts.

A simple example command:

```bash
python models/train_models.py
```

> Note: adjust the script or add a wrapper if needed for your environment.

### 4. Run the inference API locally

```bash
uvicorn monitoring.inference_api:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/health` to verify the service is running.

### 5. Run with Docker Compose

```bash
docker compose up --build
```

This starts:

- `fraud-api` on port `8000`
- `Prometheus` on port `9090`
- `Grafana` on port `3000`

### 6. Run tests

```bash
pytest tests/ -v
```

## 📌 CI/CD

GitHub Actions is configured in `cicd/github_actions.yml` with stages for:

- linting with `flake8`
- unit testing with `pytest`
- Docker image build and push
- Kubeflow pipeline deployment

## 🧪 Monitoring

The repository includes observability and monitoring components:

- `monitoring/inference_api.py` — FastAPI service with Prometheus metrics
- `monitoring/prometheus.yml` — Prometheus scrape config
- `monitoring/alert_rules.yml` — alerting rules for drift and production issues
- `docker-compose.yml` — local observability stack with Grafana and Alertmanager

## 📦 Useful Files

- `Dockerfile.inference` — builds the inference service container
- `pipelines/fraud_pipeline.py` — Kubeflow pipeline definition
- `pipelines/fraud_pipeline.yaml` — compiled pipeline package for Kubeflow
- `models/train_models.py` — model training and evaluation logic
- `data/data_preprocessing.py` — data cleaning, feature engineering, and sampling
- `tests/test_data_validation.py` — data validation checks

## 🔧 Recommended Workflow

1. Validate and preprocess data
2. Train models and compare strategy results
3. Save the best model as `models/best_model.pkl`
4. Start or build the inference API
5. Use monitoring stack to track API and model metrics
6. Automate retraining if drift is detected

## 📄 License

This project is released under the MIT License. See `LICENSE` for details.
