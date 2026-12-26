"""Load the model that was LOGGED IN MLFLOW (Model Registry) and predict live.

    python src/predict_live.py "Aap ka account block ho jayega, PIN bhej dein"
    python src/predict_live.py            (interactive: type messages, empty line to quit)

Run this after `python src/final_train.py` (which registers the model as ScamSMSDetector).
"""
import json
import sys

import mlflow
import mlflow.artifacts
import mlflow.pytorch
import torch
from mlflow.tracking import MlflowClient

from dataset import encode
from preprocess import clean

mlflow.set_tracking_uri("sqlite:///mlflow.db")
NAME = "ScamSMSDetector"

client = MlflowClient()
versions = client.search_model_versions(f"name='{NAME}'")
if not versions:
    sys.exit(f"No registered model '{NAME}' found. Run: python src/final_train.py")
mv = max(versions, key=lambda v: int(v.version))
print(f"Loading {NAME} version {mv.version} from the MLflow Model Registry (run {mv.run_id[:8]}) ...")
model = mlflow.pytorch.load_model(f"models:/{NAME}/{mv.version}")
vocab_path = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="vocab.json")
vocab = json.load(open(vocab_path, encoding="utf-8"))


def predict(text):
    x = torch.tensor([encode(clean(text), vocab)], dtype=torch.long)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0][1].item()
    return prob


def show(text):
    p = predict(text)
    print(f"  {'SCAM' if p >= 0.5 else 'SAFE'}  (scam probability {p * 100:.1f}%)  <-  {text[:70]}")


if len(sys.argv) > 1:
    show(" ".join(sys.argv[1:]))
else:
    print("Type a message and press Enter (empty line to quit).")
    while True:
        t = input("> ").strip()
        if not t:
            break
        show(t)
