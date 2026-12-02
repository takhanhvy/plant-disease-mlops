"""Transfer learning (MobileNetV3 / EfficientNet-B0) sur PlantVillage + tracking MLflow.

- log des params / metriques / modele dans MLflow
- enregistrement dans le Model Registry
- l'alias "production" est deplace sur la nouvelle version si elle bat la version actuelle
  (ou si --force-promote)

Exemple (PowerShell) :
    $env:MLFLOW_TRACKING_URI="http://localhost:5000"
    python training/train.py --data-dir data/processed --arch mobilenet_v3_small --epochs 3
"""
import argparse
import os
import time

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
from mlflow import MlflowClient
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_model(arch: str, num_classes: int, freeze_backbone: bool) -> nn.Module:
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    else:
        raise ValueError(f"arch inconnue: {arch}")
    # Les deux modeles ont une derniere couche Linear dans model.classifier
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
    return model


def make_loaders(data_dir: str, img_size: int, batch_size: int, workers: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    ds = {
        "train": datasets.ImageFolder(os.path.join(data_dir, "train"), train_tf),
        "val": datasets.ImageFolder(os.path.join(data_dir, "val"), eval_tf),
        "test": datasets.ImageFolder(os.path.join(data_dir, "test"), eval_tf),
    }
    loaders = {
        k: DataLoader(v, batch_size=batch_size, shuffle=(k == "train"), num_workers=workers)
        for k, v in ds.items()
    }
    return loaders, ds["train"].classes


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, y_true, y_pred = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total_loss += criterion(out, y).item() * x.size(0)
        y_true += y.tolist()
        y_pred += out.argmax(1).tolist()
    n = len(y_true)
    acc = sum(int(a == b) for a, b in zip(y_true, y_pred)) / n
    f1 = f1_score(y_true, y_pred, average="macro")
    return total_loss / n, acc, f1


def promote_if_better(client: MlflowClient, model_name: str, version: str, new_acc: float,
                      alias: str, force: bool):
    try:
        current = client.get_model_version_by_alias(model_name, alias)
        current_acc = client.get_run(current.run_id).data.metrics.get("test_accuracy", 0.0)
    except Exception:
        current, current_acc = None, -1.0

    if force or new_acc > current_acc:
        client.set_registered_model_alias(model_name, alias, version)
        print(f"Alias '{alias}' -> version {version} (acc {new_acc:.4f} vs {current_acc:.4f})")
    else:
        print(f"Pas de promotion : acc {new_acc:.4f} <= {current_acc:.4f} (version {current.version})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--arch", default="mobilenet_v3_small",
                   choices=["mobilenet_v3_small", "efficientnet_b0"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--no-freeze", action="store_true", help="Fine-tune tout le reseau")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--experiment", default="plant-disease")
    p.add_argument("--model-name", default=os.getenv("MODEL_NAME", "plant-disease-classifier"))
    p.add_argument("--alias", default="production")
    p.add_argument("--force-promote", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | MLflow: {mlflow.get_tracking_uri()}")

    loaders, classes = make_loaders(args.data_dir, args.img_size, args.batch_size, args.workers)
    model = build_model(args.arch, len(classes), freeze_backbone=not args.no_freeze).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run() as run:
        mlflow.log_params({**vars(args), "num_classes": len(classes), "device": device})

        for epoch in range(1, args.epochs + 1):
            model.train()
            t0, running = time.time(), 0.0
            for x, y in loaders["train"]:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimizer.step()
                running += loss.item() * x.size(0)
            train_loss = running / len(loaders["train"].dataset)
            val_loss, val_acc, val_f1 = evaluate(model, loaders["val"], device, criterion)
            mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss,
                                "val_accuracy": val_acc, "val_f1": val_f1,
                                "epoch_time_s": time.time() - t0}, step=epoch)
            print(f"[{epoch}/{args.epochs}] train_loss={train_loss:.4f} "
                  f"val_acc={val_acc:.4f} val_f1={val_f1:.4f}")

        _, test_acc, test_f1 = evaluate(model, loaders["test"], device, criterion)
        mlflow.log_metrics({"test_accuracy": test_acc, "test_f1": test_f1})
        print(f"TEST acc={test_acc:.4f} f1={test_f1:.4f}")

        # Infos de pretraitement relues par l'API au chargement du modele
        mlflow.log_dict({"classes": classes, "img_size": args.img_size, "mean": MEAN, "std": STD},
                        "preprocess.json")

        model = model.to("cpu").eval()
        mlflow.pytorch.log_model(model, artifact_path="model",
                                 registered_model_name=args.model_name)

    client = MlflowClient()
    version = client.search_model_versions(
        f"name='{args.model_name}' and run_id='{run.info.run_id}'")[0].version
    promote_if_better(client, args.model_name, version, test_acc, args.alias, args.force_promote)


if __name__ == "__main__":
    main()
