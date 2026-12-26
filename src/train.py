import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

device = "cuda" if torch.cuda.is_available() else "cpu"

def evaluate(model, loader, loss_fn):
    model.eval()
    preds, labels, total = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total += loss_fn(out, y).item() * len(y)
            preds += out.argmax(1).cpu().tolist()
            labels += y.cpu().tolist()
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    metrics = dict(loss=total / len(labels), acc=accuracy_score(labels, preds),
                   precision=p, recall=r, f1=f1)
    return metrics, preds, labels

def train_model(model, train_dl, val_dl, lr, epochs, class_weights=None, on_epoch=None, patience=5):
    model.to(device)
    w = class_weights.to(device) if class_weights is not None else None
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history, best_f1, best_state, bad_epochs = [], -1.0, None, 0

    for ep in range(epochs):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        val_m, _, _ = evaluate(model, val_dl, loss_fn)
        row = {"epoch": ep, "train_loss": total / len(train_dl.dataset)}
        row.update({f"val_{k}": v for k, v in val_m.items()})
        history.append(row)
        if on_epoch:
            on_epoch(row)
        if val_m["f1"] > best_f1:
            best_f1 = val_m["f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience and bad_epochs >= patience:   # early stopping against overfitting
                print(f"Early stopping at epoch {ep}: no validation-F1 improvement for {patience} epochs")
                break

    model.load_state_dict(best_state)
    return model, history, best_f1