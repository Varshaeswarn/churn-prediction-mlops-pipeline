from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import pandas as pd
import pickle
import os
import mlflow
import mlflow.sklearn

BASE_PATH = "/home/varsha/churn_prediction_project"
DATA_PATH = f"{BASE_PATH}/Churn_Modelling.csv"
PROCESSED_PATH = f"{BASE_PATH}/processed_data.csv"
MODEL_PATH = f"{BASE_PATH}/churn_model.pkl"
MLFLOW_TRACKING_PATH = f"{BASE_PATH}/mlruns"


def extract_data():
    df = pd.read_csv(DATA_PATH)
    print(f"Extracted {len(df)} rows from dataset")
    print(df.head())


def validate_data():
    df = pd.read_csv(DATA_PATH)
    null_counts = df.isnull().sum()
    print("Null values per column:")
    print(null_counts)
    if df.isnull().sum().sum() > 0:
        print("Warning: dataset has missing values")
    else:
        print("Validation passed: No missing values")
    print(f"Total rows: {len(df)}, Total columns: {len(df.columns)}")


def preprocess_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
    df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})
    df = pd.get_dummies(df, columns=["Geography"], drop_first=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Preprocessing done. Saved to {PROCESSED_PATH}")
    print(df.head())


def train_model():
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier

    mlflow.set_tracking_uri(f"sqlite:///{BASE_PATH}/mlflow.db")

    mlflow.set_experiment("churn_prediction")

    df = pd.read_csv(PROCESSED_PATH)
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    n_estimators = 100
    max_depth = 10

    with mlflow.start_run(run_name="random_forest_run"):
        model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )
        model.fit(X_train, y_train)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.sklearn.log_model(model, "model")

        run_id = mlflow.active_run().info.run_id
        print(f"MLflow Run ID: {run_id}")

        with open(f"{BASE_PATH}/mlflow_run_id.txt", "w") as f:
            f.write(run_id)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    X_test.to_csv(f"{BASE_PATH}/X_test.csv", index=False)
    y_test.to_csv(f"{BASE_PATH}/y_test.csv", index=False)

    print("Model training completed and logged to MLflow")


def evaluate_model():
    from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report

    mlflow.set_tracking_uri(f"sqlite:///{BASE_PATH}/mlflow.db")


    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    X_test = pd.read_csv(f"{BASE_PATH}/X_test.csv")
    y_test = pd.read_csv(f"{BASE_PATH}/y_test.csv")

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)

    print(f"Model Accuracy: {accuracy:.4f}")
    print(f"Model Precision: {precision:.4f}")
    print(f"Model Recall: {recall:.4f}")
    print(classification_report(y_test, predictions))

    with open(f"{BASE_PATH}/mlflow_run_id.txt", "r") as f:
        run_id = f.read().strip()

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)

    print("Metrics logged to MLflow")


def save_model():
    if os.path.exists(MODEL_PATH):
        print(f"Model already saved at {MODEL_PATH}")
        size_kb = os.path.getsize(MODEL_PATH) / 1024
        print(f"Model size: {size_kb:.2f} KB")
    else:
        print("Model file not found!")


with DAG(
    dag_id="churn_prediction_pipeline",
    start_date=datetime(2024, 1, 1),
    schedule_interval=None,
    catchup=False,
) as dag:

    extract_task = PythonOperator(task_id="extract_data", python_callable=extract_data)
    validate_task = PythonOperator(task_id="validate_data", python_callable=validate_data)
    preprocess_task = PythonOperator(task_id="preprocess_data", python_callable=preprocess_data)
    train_task = PythonOperator(task_id="train_model", python_callable=train_model)
    evaluate_task = PythonOperator(task_id="evaluate_model", python_callable=evaluate_model)
    save_task = PythonOperator(task_id="save_model", python_callable=save_model)

    extract_task >> validate_task >> preprocess_task >> train_task >> evaluate_task >> save_task