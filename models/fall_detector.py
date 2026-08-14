"""LSTM classifier — 5 features, 30 frames -> 3 states (NORMAL/FALLING/FALLEN)
Replicates bakhtiyorjondadajonov: 2 layers, 128 hidden, dropout 0.3, LayerNorm, 201,859 params
"""
import torch
import torch.nn as nn

class FallDetector(nn.Module):
    def __init__(self, input_dim=5, hidden=128, layers=2, dropout=0.3, num_classes=3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers>1 else 0)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):
        # x: (B, 30, 5)
        out, (h_n, c_n) = self.lstm(x)
        last = out[:, -1, :]  # (B, hidden)
        last = self.norm(last)
        last = self.drop(last)
        return self.fc(last)  # logits

    @torch.no_grad()
    def predict(self, x, threshold=0.4):
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=-1)
        # probs: [NORMAL, FALLING, FALLEN]
        return probs
