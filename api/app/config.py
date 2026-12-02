import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./local.db")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "plant-disease-classifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
