import socket
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .auth import generate_key, get_current_user, hash_key, require_admin
from .db import UsageLog, User, get_db, init_db
from .model import model_service

INSTANCE = socket.gethostname()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    model_service.try_load()  # si pas de modele "production", /predict renverra 503
    yield


app = FastAPI(title="Plant Disease API", version="0.1.0", lifespan=lifespan)


class NewUser(BaseModel):
    username: str


@app.get("/health")
def health():
    return {"status": "ok", "instance": INSTANCE,
            "model_loaded": model_service.loaded, "model_version": model_service.version}


@app.post("/predict")
async def predict(file: UploadFile = File(...),
                  user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    t0 = time.perf_counter()
    status_code, result = 200, None
    try:
        if not model_service.loaded and not model_service.try_load():
            status_code = 503
            raise HTTPException(503, "Aucun modele 'production' disponible dans MLflow")
        if not (file.content_type or "").startswith("image/"):
            status_code = 415
            raise HTTPException(415, "Le fichier doit etre une image")
        try:
            result = model_service.predict(await file.read())
        except Exception:
            status_code = 400
            raise HTTPException(400, "Image illisible")
        return {**result, "model_version": model_service.version, "instance": INSTANCE}
    finally:
        # Suivi de l'usage par utilisateur (y compris les erreurs)
        db.add(UsageLog(user_id=user.id, endpoint="/predict", status_code=status_code,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        predicted_class=result["predicted_class"] if result else None,
                        model_version=model_service.version, instance=INSTANCE))
        db.commit()


@app.get("/usage")
def usage(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = db.query(UsageLog).filter(UsageLog.user_id == user.id)
    total = q.count()
    success = q.filter(UsageLog.status_code == 200).count()
    avg_latency = db.query(func.avg(UsageLog.latency_ms)).filter(UsageLog.user_id == user.id).scalar()
    last = q.order_by(UsageLog.created_at.desc()).limit(10).all()
    return {
        "username": user.username,
        "total_requests": total,
        "successful_requests": success,
        "avg_latency_ms": round(avg_latency or 0, 1),
        "last_requests": [
            {"at": r.created_at, "endpoint": r.endpoint, "status": r.status_code,
             "predicted_class": r.predicted_class, "latency_ms": round(r.latency_ms, 1),
             "instance": r.instance}
            for r in last
        ],
    }


# ---- Admin (header X-Admin-Token) ----

@app.post("/admin/users", dependencies=[Depends(require_admin)])
def create_user(body: NewUser, db: Session = Depends(get_db)):
    key = generate_key()
    db.add(User(username=body.username, api_key_hash=hash_key(key)))
    try:
        db.commit()
    except IntegrityError:
        raise HTTPException(409, "Utilisateur deja existant")
    # La cle n'est affichee qu'une seule fois
    return {"username": body.username, "api_key": key}


@app.post("/admin/reload-model", dependencies=[Depends(require_admin)])
def reload_model():
    # Avec plusieurs replicas, seul celui qui recoit la requete recharge :
    # le plus simple reste `docker compose restart api`.
    ok = model_service.try_load()
    return {"reloaded": ok, "model_version": model_service.version, "instance": INSTANCE}
