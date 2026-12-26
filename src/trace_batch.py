"""Trace ONE batch through the model and print every tensor shape (for the viva).
    python src/trace_batch.py
"""
import json

import torch
from torch.utils.data import DataLoader

from dataset import SMSDataset, get_vocab, get_class_weights
from models import build_model

params = json.load(open("artifacts/best_params.json"))
vocab = get_vocab()
ds = SMSDataset("data/processed/train.csv", vocab)
loader = DataLoader(ds, batch_size=params["batch_size"], shuffle=True)
x, y = next(iter(loader))
model = build_model(params, len(vocab))
model.eval()

print("Dataset:", len(ds), "messages | batch size:", params["batch_size"], "| vocabulary:", len(vocab), "characters")
print(f"\nINPUT  x (character ids)      : {tuple(x.shape)}  dtype={x.dtype}   (batch, 200 characters)")
print(f"LABELS y (0=safe, 1=scam)     : {tuple(y.shape)}  dtype={y.dtype}")

hooks = []
for name, mod in model.named_modules():
    if name and not isinstance(mod, (torch.nn.ModuleList,)):
        def hook(m, inp, out, name=name):
            o = out[0] if isinstance(out, tuple) else out
            print(f"  after {name:<10} ({m.__class__.__name__:<9}) -> {tuple(o.shape)}")
        hooks.append(mod.register_forward_hook(hook))

print("\nForward pass:")
with torch.no_grad():
    logits = model(x)
for h in hooks:
    h.remove()

print("  (ReLU, max-pooling and concatenation are function calls inside forward(), so hooks do not print them:\n   3 x (batch, filters, L) -> max over L -> 3 x (batch, filters) -> concatenate -> (batch, 3*filters))")
print(f"\nLOGITS (raw scores)           : {tuple(logits.shape)}   (batch, 2 classes)")
loss_fn = torch.nn.CrossEntropyLoss(weight=get_class_weights())
loss = loss_fn(logits, y)
print(f"LOSS (weighted cross-entropy)  : {tuple(loss.shape)} = {loss.item():.4f}   (one number per batch)")
print("\nWhy this loss: two classes, softmax probabilities, class weights because scams are the minority.")
