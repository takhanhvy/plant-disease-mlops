"""Chargement du modele depuis le MLflow Model Registry (models:/<name>@<alias>)."""
import io
import threading

import mlflow
import mlflow.pytorch
import torch
from mlflow import MlflowClient
from PIL import Image
from torchvision import transforms

from .config import MLFLOW_TRACKING_URI, MODEL_ALIAS, MODEL_NAME


class ModelService:
    def __init__(self):
        self.model = None
        self.classes: list[str] = []
        self.version: str | None = None
        self.transform = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self):
        with self._lock:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
            model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}",
                                              map_location="cpu")
            cfg = mlflow.artifacts.load_dict(f"runs:/{mv.run_id}/preprocess.json")

            self.transform = transforms.Compose([
                transforms.Resize((cfg["img_size"], cfg["img_size"])),
                transforms.ToTensor(),
                transforms.Normalize(cfg["mean"], cfg["std"]),
            ])
            self.classes = cfg["classes"]
            self.model = model.eval()
            self.version = str(mv.version)
            print(f"[model] {MODEL_NAME}@{MODEL_ALIAS} -> version {self.version} chargee")

    def try_load(self) -> bool:
        try:
            self.load()
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[model] chargement impossible (modele pas encore entraine ?) : {exc}")
            return False

    @torch.no_grad()
    def predict(self, image_bytes: bytes, top_k: int = 3) -> dict:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = self.transform(img).unsqueeze(0)
        probs = torch.softmax(self.model(x), dim=1)[0]
        values, idx = probs.topk(min(top_k, len(self.classes)))
        top = [{"class": self.classes[i], "probability": round(v.item(), 4)}
               for v, i in zip(values, idx.tolist())]
        return {"predicted_class": top[0]["class"], "confidence": top[0]["probability"], "top_k": top}


model_service = ModelService()
