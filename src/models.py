import torch
import torch.nn as nn
import torch.nn.functional as F

class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb=64, filters=128, kernels=(3, 4, 5), dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k) for k in kernels])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(filters * len(kernels), 2)

    def forward(self, x):
        x = self.emb(x).transpose(1, 2)
        x = [F.relu(c(x)).max(dim=2)[0] for c in self.convs]
        return self.fc(self.drop(torch.cat(x, dim=1)))

class CharBiLSTM(nn.Module):
    def __init__(self, vocab_size, emb=64, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, 2)

    def forward(self, x):
        out, _ = self.lstm(self.emb(x))
        return self.fc(self.drop(out.max(dim=1)[0]))

def build_model(params, vocab_size):
    """Builds a model from a params dict (used by tuning, final training and the web app)."""
    if params["model_type"] == "cnn":
        kernels = tuple(int(k) for k in str(params["kernels"]).split("-"))
        return CharCNN(vocab_size, params["emb"], params["filters"], kernels, params["dropout"])
    return CharBiLSTM(vocab_size, params["emb"], params["hidden"], params["dropout"])