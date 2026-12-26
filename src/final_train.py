"""Trains the best model, evaluates ONCE on the test set, saves plots + model, registers it in MLflow."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch.utils.data import DataLoader

from dataset import SMSDataset, get_class_weights, get_vocab
from models import build_model
from report import group_metrics, to_markdown
from train import evaluate, train_model

EPOCHS = int(os.environ.get("EPOCHS", 20))
torch.manual_seed(42)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("scam-sms-detector")

params = json.load(open("artifacts/best_params.json"))
vocab = get_vocab()
train_ds = SMSDataset("data/processed/train.csv", vocab)
val_ds = SMSDataset("data/processed/val.csv", vocab)
test_ds = SMSDataset("data/processed/test.csv", vocab)
cw = get_class_weights()

with mlflow.start_run(run_name="final_best_model"):
    mlflow.log_params(params)
    mlflow.log_param("epochs", EPOCHS)
    model = build_model(params, len(vocab))
    tdl = DataLoader(train_ds, batch_size=params["batch_size"], shuffle=True)
    vdl = DataLoader(val_ds, batch_size=64)

    def log_epoch(r):
        for k, v in r.items():
            if k != "epoch":
                mlflow.log_metric(k, v, step=r["epoch"])

    model, history, best_val = train_model(model, tdl, vdl, params["lr"], EPOCHS, cw, log_epoch)

    # ---- Test set is used ONCE, here ----
    loss_fn = torch.nn.CrossEntropyLoss()
    test_m, preds, labels = evaluate(model, DataLoader(test_ds, batch_size=64), loss_fn)
    mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
    print("TEST RESULTS:", {k: round(v, 4) for k, v in test_m.items()})

    # ---- Per-group results (English vs Roman Urdu, UCI vs template vs real messages) ----
    tdf = pd.read_csv("data/processed/test.csv")
    tdf["pred"] = preds
    table = group_metrics(tdf)
    print(to_markdown(table))
    for r in table.itertuples():
        tag = r.group.replace("=", "_")
        mlflow.log_metric(f"test_f1_{tag}", r.f1)
        mlflow.log_metric(f"test_recall_{tag}", r.recall)
    table.to_json("artifacts/per_group_metrics.json", orient="records", indent=2)
    open("artifacts/per_group_metrics.md", "w", encoding="utf-8").write(to_markdown(table))

    # ---- Plots ----
    plt.figure(figsize=(6, 4))
    plt.plot([h["train_loss"] for h in history], label="train loss")
    plt.plot([h["val_loss"] for h in history], label="val loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.title("Loss curves")
    plt.tight_layout(); plt.savefig("artifacts/loss_curves.png", dpi=120); plt.close()

    ConfusionMatrixDisplay(confusion_matrix(labels, preds), display_labels=["Safe", "Scam"]).plot(cmap="Blues")
    plt.title("Confusion matrix (test set)")
    plt.tight_layout(); plt.savefig("artifacts/confusion_matrix.png", dpi=120); plt.close()

    for f in ["loss_curves.png", "confusion_matrix.png", "vocab.json", "best_params.json",
              "per_group_metrics.json", "per_group_metrics.md"]:
        mlflow.log_artifact(f"artifacts/{f}")

    # ---- Save for the web app ----
    model = model.cpu()
    torch.save({"state": model.state_dict(), "params": params}, "artifacts/model.pt")
    with open("artifacts/test_metrics.json", "w") as f:
        json.dump(test_m, f, indent=2)

    # ---- Register in the MLflow Model Registry (new MLflow needs an input_example) ----
    sample = next(iter(vdl))[0][:1].numpy()
    try:
        mlflow.pytorch.log_model(model, name="model", registered_model_name="ScamSMSDetector", input_example=sample)
        print("Model registered as ScamSMSDetector")
    except Exception as e:
        print("log_model failed:", repr(e)[:300])
        mlflow.log_artifact("artifacts/model.pt")
        print("Saved model.pt as an MLflow artifact instead")
