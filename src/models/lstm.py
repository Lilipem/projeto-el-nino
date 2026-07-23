from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def make_sequences(series: np.ndarray, window: int, horizon: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for i in range(window, len(series) - horizon):
        xs.append(series[i - window:i])
        ys.append(series[i + horizon - 1])
    X = np.array(xs, dtype=np.float32).reshape(-1, window, 1)
    y = np.array(ys, dtype=np.float32)
    return X, y


class LSTMForecaster(nn.Module):
    def __init__(self, hidden_size: int = 64, num_layers: int = 2,
                 dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def train_lstm(X_train: np.ndarray, y_train: np.ndarray, cfg: dict,
               seed: int = 42, verbose: bool = True) -> LSTMForecaster:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LSTMForecaster(cfg["hidden_size"], cfg["num_layers"],
                           cfg["dropout"]).to(device)

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)
    optim = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(cfg["epochs"]):
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optim.step()
            total += loss.item() * len(xb)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  epoca {epoch + 1}/{cfg['epochs']}  mse={total / len(ds):.4f}")

    return model.to("cpu")


@torch.no_grad()
def predict_lstm(model: LSTMForecaster, X: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.from_numpy(X.astype(np.float32))).numpy()