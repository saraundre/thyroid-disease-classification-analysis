"""The four neural network designs, in PyTorch.

The 2023 versions were written in Keras. These keep the same layers, widths,
dropout rates, optimiser (Adam, learning rate 0.001), batch size (32) and
epoch counts (the count that scored best in 2023 for each). The convolutional
and recurrent designs read the 20 features as a sequence of 20 values with one
channel. One difference: PyTorch's LSTM cell uses tanh internally, where the
Keras layer was set to ReLU.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_FEATURES = 20  # columns produced by data.Preprocessor
N_CLASSES = 3   # hyperthyroid, hypothyroid, negative

# Every network returns raw scores (logits), one per class. The softmax is
# applied inside the loss during training, and predict() takes the largest
# score, so no final softmax layer is needed.


class DenseNet(nn.Module):
    """Framework 1: Dense(64) - Dropout(0.2) - Dense(32) - Dropout(0.2) - Dense(3)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, N_CLASSES),
        )

    def forward(self, x):
        # x: (batch, 20) -> (batch, 3)
        return self.net(x)


class LSTMNet(nn.Module):
    """Framework 2: LSTM(64) over the 20 features as steps - Dropout - Dense(32) - Dropout - Dense(3)."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=64, batch_first=True)
        self.head = nn.Sequential(
            nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, N_CLASSES),
        )

    def forward(self, x):
        # Treat the 20 features as 20 time steps of one value each:
        # (batch, 20) -> (batch, 20, 1). The LSTM's final hidden state,
        # (batch, 64), summarises the whole record.
        _, (h, _) = self.lstm(x.unsqueeze(-1))
        return self.head(h[-1])


class DenseThenConvNet(nn.Module):
    """Framework 3: per-step Dense(64, 128, 128) - global max pool - Conv1D(64, 3) - max pool - Dense(3)."""

    def __init__(self):
        super().__init__()
        self.dense = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.5),
        )
        self.conv = nn.Sequential(nn.Conv1d(1, 64, 3), nn.ReLU(), nn.MaxPool1d(2))
        self.out = nn.Linear(64 * 63, N_CLASSES)

    def forward(self, x):
        # The same dense layers are applied to each feature value separately,
        # then the strongest response per channel is kept across the 20
        # features and convolved as a 128-step signal.
        h = self.dense(x.unsqueeze(-1))          # (batch, 20, 128)
        h = h.max(dim=1).values.unsqueeze(1)     # (batch, 1, 128)
        h = self.conv(h)                          # (batch, 64, 63)
        return self.out(h.flatten(1))


class MLPCNNNet(nn.Module):
    """Framework 4: an MLP branch and a 1D CNN branch, each ending in 3 softmax outputs,
    concatenated and passed through Dense(64) - Dense(3)."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(N_FEATURES, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, N_CLASSES), nn.Softmax(dim=1),
        )
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 32, 3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Flatten(), nn.Linear(64 * 3, N_CLASSES), nn.Softmax(dim=1),
        )
        self.head = nn.Sequential(nn.Linear(2 * N_CLASSES, 64), nn.ReLU(), nn.Linear(64, N_CLASSES))

    def forward(self, x):
        # The MLP reads the record as a flat vector; the CNN reads it as a
        # one-channel signal, (batch, 1, 20). Their two 3-class outputs are
        # joined into 6 values and combined by the head.
        return self.head(torch.cat([self.mlp(x), self.cnn(x.unsqueeze(1))], dim=1))


# Name -> (network class, training epochs).
NETWORKS = {
    "NN 1: dense": (DenseNet, 50),
    "NN 2: LSTM": (LSTMNet, 200),
    "NN 3: dense then CNN": (DenseThenConvNet, 50),
    "NN 4: MLP + CNN": (MLPCNNNet, 500),
}


class TorchClassifier:
    """Minimal fit/predict wrapper so the networks run through the same evaluation as scikit-learn models.

    As in the 2023 Keras runs, 20% of the training rows are held out for
    monitoring and not trained on. They are drawn at random rather than taken
    from the end, because an oversampler appends its synthetic rows at the end.
    """

    def __init__(self, network, epochs: int, seed: int = 0, batch_size: int = 32, lr: float = 1e-3):
        """network is the nn.Module class (not an instance); a new one is built on every fit()."""
        self.network, self.epochs, self.seed = network, epochs, seed
        self.batch_size, self.lr = batch_size, lr

    def fit(self, X, y):
        """Train a new network on X (n_rows, 20) and integer labels y."""
        # Seed both PyTorch (weight initialisation, dropout) and NumPy
        # (row order), so a run can be repeated exactly.
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(y), dtype=torch.long)

        # Keep a random 80% of the rows for training (see the class docstring).
        n_train = int(len(X) * 0.8)
        keep = torch.as_tensor(rng.permutation(len(X))[:n_train])
        X, y = X[keep], y[keep]

        self.model_ = self.network()
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()  # softmax and log-loss in one step
        self.model_.train()  # dropout on
        for _ in range(self.epochs):
            # Shuffle every epoch, then take mini-batches of batch_size rows.
            order = torch.as_tensor(rng.permutation(n_train))
            for start in range(0, n_train, self.batch_size):
                idx = order[start:start + self.batch_size]
                opt.zero_grad()
                loss_fn(self.model_(X[idx]), y[idx]).backward()
                opt.step()
        return self

    def predict(self, X):
        """Return the class with the highest score for each row."""
        self.model_.eval()  # dropout off
        with torch.no_grad():  # no gradients needed for prediction
            logits = self.model_(torch.as_tensor(np.asarray(X), dtype=torch.float32))
        return logits.argmax(dim=1).numpy()


def neural_models(seed: int = 0) -> dict:
    """Name -> untrained TorchClassifier for the four networks."""
    return {name: TorchClassifier(net, epochs, seed=seed) for name, (net, epochs) in NETWORKS.items()}
