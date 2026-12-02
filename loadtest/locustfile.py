"""Test de charge de l'API (via nginx).

PowerShell :
    $env:API_KEY="pk_..."; $env:SAMPLE_IMAGE="data/processed/test/<classe>/<image>.jpg"
    locust -f loadtest/locustfile.py --host http://localhost:8080
puis ouvrir http://localhost:8089

Mode sans interface (ex. 50 users, 2 min) :
    locust -f loadtest/locustfile.py --host http://localhost:8080 --headless -u 50 -r 5 -t 2m --csv loadtest/results
"""
import os

from locust import HttpUser, between, task

API_KEY = os.environ["API_KEY"]
SAMPLE_IMAGE = os.environ["SAMPLE_IMAGE"]

with open(SAMPLE_IMAGE, "rb") as f:
    IMAGE_BYTES = f.read()


class ApiUser(HttpUser):
    wait_time = between(0.5, 2)

    def on_start(self):
        self.client.headers.update({"X-API-Key": API_KEY})

    @task(10)
    def predict(self):
        self.client.post("/predict", files={"file": ("leaf.jpg", IMAGE_BYTES, "image/jpeg")})

    @task(1)
    def health(self):
        self.client.get("/health")

    @task(1)
    def usage(self):
        self.client.get("/usage")
