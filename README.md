# Customer Churn Prediction Pipeline

An end-to-end machine learning pipeline that predicts whether a bank customer will churn (leave the bank). Built using Apache Airflow for orchestration, MLflow for experiment tracking, FastAPI for model serving, and Docker for containerization.

---

## Architecture 

Churn_Modelling.csv

|

v

Apache Airflow Pipeline

Extract -> Validate -> Preprocess -> Train -> Evaluate -> Save

|

v   (MLflow tracks accuracy, precision, recall, params)

churn_model.pkl

|

v

Docker Container

FastAPI app (POST /predict, Swagger UI at /docs)

|

v

Client receives churn prediction

---

## Tech Stack

- **Python** — core language
- **Apache Airflow** — workflow orchestration
- **Pandas** — data preprocessing
- **Scikit-learn** — model training (Random Forest)
- **MLflow** — experiment tracking and model versioning
- **FastAPI** — REST API for serving predictions
- **Docker** — containerization

---

## Pipeline Stages

| Stage | Description |
|-------|-------------|
| Extract | Reads raw customer data from CSV |
| Validate | Checks for missing values and data integrity |
| Preprocess | Encodes categorical columns (Gender, Geography) |
| Train | Trains a Random Forest classifier, logs params to MLflow |
| Evaluate | Computes accuracy, precision, recall, logs metrics to MLflow |
| Save | Persists the trained model as `churn_model.pkl` |

---

## Dataset

Bank customer dataset with 10,000 records. Features include CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, and EstimatedSalary. Target column: `Exited` (1 = churned, 0 = retained).

---

## Running the Airflow Pipeline

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install apache-airflow

export AIRFLOW_HOME=~/churn_prediction_project/airflow
airflow db init
airflow users create --username admin --password admin --firstname Admin --lastname User --role Admin --email admin@example.com

airflow webserver --port 8080
airflow scheduler
```

Open `localhost:8080` and trigger the `churn_prediction_pipeline` DAG.

---

## MLflow Tracking

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open `localhost:5000` to view logged parameters and metrics.

---

## Running the API Locally

```bash
uvicorn app:app --reload --port 8000
```

Open `localhost:8000/docs` for the Swagger UI.

---

## Running with Docker

```bash
docker build -t churn-api .
docker run -d -p 8000:8000 --name churn-api-container churn-api
```

Open `localhost:8000/docs` to test the `/predict` endpoint.

---

## Sample Request

```json
POST /predict
{
  "CreditScore": 650,
  "Gender": 1,
  "Age": 35,
  "Tenure": 5,
  "Balance": 50000,
  "NumOfProducts": 2,
  "HasCrCard": 1,
  "IsActiveMember": 1,
  "EstimatedSalary": 75000,
  "Geography_Germany": 0,
  "Geography_Spain": 0
}
```

## Sample Response

```json
{
  "churn_prediction": "No"
}
```

---

## Project Structure

churn_prediction_project/

├── airflow/

│   └── dags/

│       └── churn_pipeline_dag.py

├── app.py

├── Dockerfile

├── requirements.txt

├── Churn_Modelling.csv

└── README.md