import json
import optuna
import mlflow
import torch
from torch.utils.data import DataLoader
from dataset import SMSDataset, get_vocab, get_class_weights
from models import build_model
from train import train_model

N_TRIALS = 25
EPOCHS = 8
TIMEOUT_SEC = 40 * 60

torch.manual_seed(42)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("scam-sms-detector")

vocab = get_vocab()
train_ds = SMSDataset("data/processed/train.csv", vocab)
val_ds = SMSDataset("data/processed/val.csv", vocab)
cw = get_class_weights()

def objective(trial):
    params = dict(
        model_type=trial.suggest_categorical("model_type", ["cnn", "bilstm"]),
        emb=trial.suggest_categorical("emb", [32, 64, 128]),
        dropout=trial.suggest_float("dropout", 0.1, 0.5),
        lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        batch_size=trial.suggest_categorical("batch_size", [32, 64]),
    )
    if params["model_type"] == "cnn":
        params["filters"] = trial.suggest_categorical("filters", [64, 128, 256])
        params["kernels"] = trial.suggest_categorical("kernels", ["3-4-5", "2-3-4", "3-5-7"])
    else:
        params["hidden"] = trial.suggest_categorical("hidden", [64, 128])

    with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
        mlflow.log_params(params)
        model = build_model(params, len(vocab))
        tdl = DataLoader(train_ds, batch_size=params["batch_size"], shuffle=True)
        vdl = DataLoader(val_ds, batch_size=64)

        def log_epoch(r):
            for k, v in r.items():
                if k != "epoch":
                    mlflow.log_metric(k, v, step=r["epoch"])

        _, _, best_f1 = train_model(model, tdl, vdl, params["lr"], EPOCHS, cw, log_epoch)
        mlflow.log_metric("best_val_f1", best_f1)
    return best_f1

if __name__ == "__main__":
    with mlflow.start_run(run_name="optuna_study"):
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT_SEC)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_f1", study.best_value)
        mlflow.log_metric("n_trials_completed", len(study.trials))
        with open("artifacts/best_params.json", "w") as f:
            json.dump(study.best_params, f, indent=2)
        print("\nBEST VAL F1:", study.best_value)
        print("BEST PARAMS:", study.best_params)