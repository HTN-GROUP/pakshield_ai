import torch
from torch.utils.data import DataLoader
from dataset import SMSDataset, get_vocab, get_class_weights
from models import build_model
from train import train_model, evaluate, device

vocab = get_vocab()
train_ds = SMSDataset("data/processed/train.csv", vocab)
val_ds = SMSDataset("data/processed/val.csv", vocab)
test_ds = SMSDataset("data/processed/test.csv", vocab)
cw = get_class_weights()
print("Device:", device, "| Vocab size:", len(vocab), "| Class weights:", cw.tolist())

for mtype in ["cnn", "bilstm"]:
    params = dict(model_type=mtype, emb=64, filters=128, kernels="3-4-5", hidden=128, dropout=0.3)
    model = build_model(params, len(vocab))
    tdl = DataLoader(train_ds, batch_size=32, shuffle=True)
    vdl = DataLoader(val_ds, batch_size=64)
    model, hist, best = train_model(model, tdl, vdl, lr=1e-3, epochs=5, class_weights=cw,
                                    on_epoch=lambda r: print(mtype, {k: round(v, 3) for k, v in r.items()}))
    m, _, _ = evaluate(model, DataLoader(test_ds, batch_size=64), torch.nn.CrossEntropyLoss())
    print(f"==> {mtype} TEST:", {k: round(v, 3) for k, v in m.items()}, "\n")