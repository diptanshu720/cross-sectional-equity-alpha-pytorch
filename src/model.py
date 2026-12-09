from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

FEATURE_COLS = ["ret_1d", "ret_5d", "ret_21d", "vol_21d", "dist_ma20", "vol_ratio"]
TARGET_COL = "target_cs"


class CrossSectionalAlphaNet(nn.Module):
    def __init__(self, in_features: int = 6, hidden_dim: int = 32, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_and_predict(panel_path: str = "data/features_panel.parquet") -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    panel = pd.read_parquet(panel_path)
    dates = panel.index.get_level_values("Date")

    # Strict chronological split (zero future leakage)
    train_mask = dates < "2023-01-01"
    val_mask = (dates >= "2023-01-01") & (dates < "2024-01-01")
    test_mask = dates >= "2024-01-01"

    train_df = panel[train_mask]
    val_df = panel[val_mask]
    test_df = panel[test_mask].copy()

    X_train = torch.tensor(train_df[FEATURE_COLS].values, dtype=torch.float32)
    y_train = torch.tensor(train_df[TARGET_COL].values, dtype=torch.float32)

    X_val = torch.tensor(val_df[FEATURE_COLS].values, dtype=torch.float32)
    y_val = torch.tensor(val_df[TARGET_COL].values, dtype=torch.float32)

    X_test = torch.tensor(test_df[FEATURE_COLS].values, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=256, shuffle=True)

    model = CrossSectionalAlphaNet(in_features=len(FEATURE_COLS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = nn.HuberLoss(delta=0.02)  # Robust to single-day earnings outliers

    best_val_loss = float("inf")
    Path("models").mkdir(exist_ok=True)

    for epoch in range(1, 26):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "models/alpha_net.pt")

        if epoch % 5 == 0:
            print(f"Epoch {epoch:02d} | Val Huber Loss: {val_loss:.6f}")

    # Load best validation checkpoint and generate out-of-sample (2024-2026) signals
    model.load_state_dict(torch.load("models/alpha_net.pt", weights_only=True))
    model.eval()
    with torch.no_grad():
        test_df["alpha_pred"] = model(X_test).numpy()

    test_df.to_parquet("data/oos_predictions.parquet")
    print(f"Saved out-of-sample predictions: {test_df.shape} rows/cols")


if __name__ == "__main__":
    train_and_predict()