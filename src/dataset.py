import json
import pandas as pd
import torch
from torch.utils.data import Dataset

MAX_LEN = 200

def build_vocab(texts):
    chars = sorted(set("".join(texts)))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for c in chars:
        vocab[c] = len(vocab)
    return vocab

def encode(text, vocab, max_len=MAX_LEN):
    ids = [vocab.get(c, 1) for c in str(text)[:max_len]]
    return ids + [0] * (max_len - len(ids))

class SMSDataset(Dataset):
    def __init__(self, csv_path, vocab):
        df = pd.read_csv(csv_path)
        self.x = torch.tensor([encode(t, vocab) for t in df.text.astype(str)], dtype=torch.long)
        self.y = torch.tensor(df.label.values, dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.x[i], self.y[i]

def get_vocab(train_csv="data/processed/train.csv", save_path="artifacts/vocab.json"):
    df = pd.read_csv(train_csv)
    vocab = build_vocab(df.text.astype(str))
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    return vocab

def get_class_weights(train_csv="data/processed/train.csv"):
    counts = pd.read_csv(train_csv).label.value_counts().sort_index().values
    total = counts.sum()
    return torch.tensor([total / (2 * counts[0]), total / (2 * counts[1])], dtype=torch.float)