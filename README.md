# plant-disease-mlops

Mini-projet MLOps : classification d'images (maladies des feuilles, PlantVillage) déployée en production avec FastAPI, Docker, MLflow, Terraform (Azure), CI/CD GitHub Actions, authentification par token, tests de charge Locust et scaling horizontal.

## Architecture

```
               ┌──────────┐      ┌───────────────┐
 navigateur ──▶│ ui :8501 │─────▶│ nginx :8080   │  (load balancer round-robin)
               └──────────┘      └──────┬────────┘
 client (curl/locust) ─────────────────▶│
                                 ┌──────┴──────┐
                                 │ api x N     │  FastAPI, X-API-Key
                                 └──┬───────┬──┘
                                    │       │ models:/plant-disease-classifier@production
                           ┌────────▼─┐  ┌──▼────────────┐
                           │ postgres │◀─│ mlflow :5000  │  tracking + registry + artefacts
                           └──────────┘  └───────────────┘
                 (users, usage_logs, + backend MLflow)
```

```
training/        prepare_data.py (sous-ensemble ~10 classes), train.py (transfer learning + MLflow)
api/             FastAPI : /predict, /usage, /health, /admin/users, /admin/reload-model
ui/              Streamlit
mlflow/          image MLflow + driver Postgres
nginx/           config du load balancer
postgres/init/   création de la base "mlflow"
loadtest/        locustfile.py
infra/terraform/ VM Azure (Docker installé via cloud-init)
.github/workflows/cd.yml   build -> push GHCR -> deploy SSH
```

## 1. Lancer la stack en local (niveau 0)

```powershell
copy .env.example .env      # puis modifier POSTGRES_PASSWORD et ADMIN_TOKEN
docker compose up -d --build
```

- API : http://localhost:8080/docs
- UI : http://localhost:8501
- MLflow : http://localhost:5000

Au premier démarrage, l'API tourne mais `/predict` renvoie 503 : aucun modèle n'est encore en `production`. C'est normal, voir l'étape 2.

## 2. Données + entraînement (à faire toi-même)

1. Environnement Python 3.11/3.12 (torch CPU, ou la version CUDA si tu as un GPU) :
   ```powershell
   py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
   pip install -r training/requirements.txt
   ```
2. Données : téléchargement automatique depuis [spmohanty/plantvillage-dataset](https://github.com/spmohanty/plantvillage-dataset) (`raw/color`). Le script fait un clone partiel, ne récupère que 10 classes × 400 images max (tomate, pomme de terre, poivron) puis découpe en train/val/test dans `data/processed` :
   ```powershell
   python training/download_data.py
   ```
   Options : `--max-per-class 200`, `--classes ...`, `--list-classes` (les 38 classes). `prepare_data.py` reste utilisable seul sur un autre dossier d'images.
3. (rien à faire, l'étape 2 a déjà préparé `data/processed`)
4. Entraînement, la stack docker doit tourner pour MLflow :
   ```powershell
   $env:MLFLOW_TRACKING_URI="http://localhost:5000"
   python training/train.py --arch mobilenet_v3_small --epochs 3
   ```
   Le modèle est enregistré dans le registry `plant-disease-classifier`, et l'alias `production` est posé si la test accuracy est meilleure que la version actuelle (`--force-promote` pour forcer). `--arch efficientnet_b0` pour comparer dans MLflow.
5. Faire charger le nouveau modèle par l'API : `docker compose restart api`.

## 3. Utilisateurs et clés API

```powershell
docker compose exec api python -m app.create_user alice
```
ou via l'endpoint admin :
```powershell
curl.exe -X POST http://localhost:8080/admin/users -H "X-Admin-Token: <ADMIN_TOKEN>" -H "Content-Type: application/json" -d '{\"username\":\"bob\"}'
```
La clé n'est affichée qu'une fois ; seul son hash SHA-256 est stocké en base.

```powershell
curl.exe -X POST http://localhost:8080/predict -H "X-API-Key: pk_..." -F "file=@feuille.jpg"
curl.exe http://localhost:8080/usage -H "X-API-Key: pk_..."
```

## 4. Scaling horizontal (niveau 3) + test de charge

```powershell
docker compose up -d --scale api=3
```
nginx re-résout `api` toutes les 5 s et répartit en round-robin. Le header de réponse `X-Upstream` et le champ `instance` de `/predict` montrent quel replica a répondu.

```powershell
pip install locust
$env:API_KEY="pk_..."; $env:SAMPLE_IMAGE="data/processed/test/<classe>/<image>.jpg"
locust -f loadtest/locustfile.py --host http://localhost:8080
```
Idée de comparaison pour le rapport : même scénario (ex. 50 users) avec `--scale api=1` puis `api=3`, et comparer RPS / p95.

## 5. Déploiement Azure (à faire toi-même)

```powershell
az login
cd infra/terraform
copy terraform.tfvars.example terraform.tfvars   # subscription_id, allowed_ip (ton IP/32), clé SSH
terraform init
terraform apply
```
Le port 22 est ouvert à tous par défaut (`ssh_source = "*"`) car les runners GitHub Actions n'ont pas d'IP fixe ; la VM n'accepte que l'authentification par clé. MLflow (5000) reste limité à `allowed_ip`.

Puis sur la VM (`ssh azureuser@<ip>`), une seule fois : créer `/opt/plant-disease/.env` (même contenu que `.env.example`, avec de vrais secrets) en mettant `IMAGE_PREFIX=ghcr.io/<owner>/plant-disease` pour que les commandes `docker compose` lancées à la main utilisent les images GHCR.

**Secrets GitHub** (Settings → Secrets and variables → Actions) :
- secrets : `VM_HOST` (IP publique), `VM_USER` (`azureuser`), `VM_SSH_KEY` (clé privée SSH)
- variables : `DEPLOY_ENABLED=true`, optionnel `API_REPLICAS` (3 par défaut)

Chaque push sur `main` build les images `api`, `ui`, `mlflow`, les pousse sur GHCR (`ghcr.io/<owner>/plant-disease-*`) puis redéploie la VM.

Le MLflow de la VM est vide au départ : relancer `train.py` avec `$env:MLFLOW_TRACKING_URI="http://<ip-vm>:5000"` (port ouvert seulement pour `allowed_ip`), puis `docker compose restart api` sur la VM.

Pense à `terraform destroy` quand tu ne t'en sers plus (crédits).

## Bonus possibles

- Canary : deux services `api` / `api-canary` (alias `production` / `challenger`) avec des poids dans nginx.
- Data drift avec Evidently sur les images reçues (luminosité, taille, distribution des classes prédites).
- Quantization dynamique (`torch.quantization.quantize_dynamic`) et comparaison de latence avec Locust.
