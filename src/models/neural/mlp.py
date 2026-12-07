"""
Configurable PyTorch Multi-Layer Perceptron for regression.
"""

import copy

import numpy as np
import torch
import torch.nn as nn

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, RegressorMixin

from torch.utils.data import DataLoader, TensorDataset


DEFAULT_PARAMS = {
    "hidden_layers": (16, 32),
    "activation": "relu",
    "dropout": 0.0,
    "loss": "mae",
    "optimizer": "adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "batch_size": 32,
    "max_epochs": 30,
    "patience": 10,
    "min_delta": 0.0,
    "validation_fraction": 0.15,
    "standardize": True,
    "standardize_target": False,
    "device": "auto",
    "random_state": 42,
}


PARAM_GRID = {
    "hidden_layers": [
        (16, 32),
        (32,),
        (64,),
        (64, 32),
    ],
    "learning_rate": [0.0003, 0.001],
    "weight_decay": [0.0, 0.0001, 0.001, 0.01],
    "loss": ["mae", "mse"],
}


class MLPNetwork(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_layers=(16, 32),
        activation="relu",
        dropout=0.0,
    ):
        super().__init__()

        activations = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
            "leaky_relu": nn.LeakyReLU,
        }

        if activation not in activations:
            raise ValueError(f"Unknown activation: {activation}")

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_layers:

            layers.append(
                nn.Linear(previous_dim, hidden_dim)
            )

            layers.append(
                activations[activation]()
            )

            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


class MLP(RegressorMixin, BaseEstimator):

    def __init__(
        self,
        hidden_layers=(16, 32),
        activation="relu",
        dropout=0.0,
        loss="mae",
        optimizer="adam",
        learning_rate=0.001,
        weight_decay=0.0,
        batch_size=32,
        max_epochs=30,
        patience=10,
        min_delta=0.0,
        validation_fraction=0.15,
        standardize=True,
        standardize_target=False,
        device="auto",
        random_state=42,
    ):

        self.hidden_layers = hidden_layers
        self.activation = activation
        self.dropout = dropout
        self.loss = loss
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.validation_fraction = validation_fraction
        self.standardize = standardize
        self.standardize_target = standardize_target
        self.device = device
        self.random_state = random_state

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    def _get_device(self):

        if self.device == "auto":
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        device = torch.device(self.device)

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        return device

    # --------------------------------------------------------
    # Loss function
    # --------------------------------------------------------

    def _get_loss(self):

        losses = {
            "mae": nn.L1Loss,
            "mse": nn.MSELoss,
            "huber": nn.HuberLoss,
            "smooth_l1": nn.SmoothL1Loss,
        }

        if self.loss not in losses:
            raise ValueError(f"Unknown loss: {self.loss}")

        return losses[self.loss]()

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    def _get_optimizer(self):

        optimizers = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
            "sgd": torch.optim.SGD,
            "rmsprop": torch.optim.RMSprop,
        }

        if self.optimizer not in optimizers:
            raise ValueError(
                f"Unknown optimizer: {self.optimizer}"
            )

        return optimizers[self.optimizer](
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    def fit(self, X, y, X_val=None, y_val=None):

        torch.manual_seed(self.random_state)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        self.device_ = self._get_device()

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)

        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("Invalid training data shape.")

        if (X_val is None) != (y_val is None):
            raise ValueError(
                "Provide both X_val and y_val."
            )

        # Internal validation when none is provided
        if X_val is None:

            X_train, X_val, y_train, y_val = train_test_split(
                X,
                y,
                test_size=self.validation_fraction,
                random_state=self.random_state,
            )

        else:

            X_train = X
            y_train = y

            X_val = np.asarray(X_val, dtype=np.float32)
            y_val = np.asarray(
                y_val, dtype=np.float32
            ).reshape(-1)

        if X_val.ndim != 2:
            raise ValueError("Invalid validation data shape.")

        if X_train.shape[1] != X_val.shape[1]:
            raise ValueError("Feature dimensions do not match.")

        if len(X_val) != len(y_val):
            raise ValueError("Validation sizes do not match.")

        for array in (X_train, X_val, y_train, y_val):
            if not np.isfinite(array).all():
                raise ValueError(
                    "Missing or infinite values. "
                    "Apply preprocessing before training."
                )

        self.n_features_in_ = X_train.shape[1]

        # Feature scaling: fitted on training data only
        self.scaler_ = None

        if self.standardize:

            self.scaler_ = StandardScaler()

            X_train = self.scaler_.fit_transform(X_train)
            X_val = self.scaler_.transform(X_val)

        # Optional target scaling
        self.target_mean_ = 0.0
        self.target_std_ = 1.0

        if self.standardize_target:

            self.target_mean_ = float(np.mean(y_train))
            self.target_std_ = max(
                float(np.std(y_train)), 1e-8
            )

        y_train_scaled = (
            y_train - self.target_mean_
        ) / self.target_std_

        # DataLoader
        train_dataset = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train_scaled, dtype=torch.float32),
        )

        generator = torch.Generator()
        generator.manual_seed(self.random_state)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        X_val_tensor = torch.tensor(
            X_val,
            dtype=torch.float32,
            device=self.device_,
        )

        # Initialize network
        self.model_ = MLPNetwork(
            input_dim=self.n_features_in_,
            hidden_layers=self.hidden_layers,
            activation=self.activation,
            dropout=self.dropout,
        ).to(self.device_)

        criterion = self._get_loss()
        optimizer = self._get_optimizer()

        self.history_ = []

        self.best_val_mae_ = float("inf")
        self.best_epoch_ = 0

        best_state = None
        stale_epochs = 0

        # Training loop
        for epoch in range(1, self.max_epochs + 1):

            self.model_.train()

            train_loss = 0.0
            train_abs_error = 0.0
            n_samples = 0

            for features, targets in train_loader:

                features = features.to(self.device_)
                targets = targets.to(self.device_)

                optimizer.zero_grad()

                predictions = self.model_(features)

                loss = criterion(predictions, targets)

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * len(targets)
                train_abs_error += (predictions.detach() - targets).abs().sum().item() * self.target_std_
                n_samples += len(targets)

            train_loss /= n_samples

            # Validation
            self.model_.eval()

            with torch.no_grad():

                val_output = self.model_(X_val_tensor)
                val_targets = torch.as_tensor(
                    (y_val - self.target_mean_) / self.target_std_,
                    dtype=val_output.dtype,
                    device=self.device_,
                ).reshape_as(val_output)
                val_loss = criterion(val_output, val_targets).item()
                val_predictions = val_output.cpu().numpy()

            # Return to original physical units
            val_predictions = (
                val_predictions * self.target_std_
                + self.target_mean_
            )

            val_mae = float(
                np.mean(np.abs(val_predictions - y_val))
            )

            val_rmse = float(
                np.sqrt(
                    np.mean((val_predictions - y_val) ** 2)
                )
            )

            if not np.isfinite(val_mae):
                raise RuntimeError(
                    "Training diverged: non-finite validation loss."
                )

            self.history_.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_mae": train_abs_error / n_samples,
                "val_loss": val_loss,
                "val_mae": val_mae,
                "val_rmse": val_rmse,
            })

            # Early stopping based on validation MAE
            if val_mae < self.best_val_mae_ - self.min_delta:

                self.best_val_mae_ = val_mae
                self.best_epoch_ = epoch

                best_state = copy.deepcopy(
                    self.model_.state_dict()
                )

                stale_epochs = 0

            else:

                stale_epochs += 1

            if stale_epochs >= self.patience:
                break

        # Restore best model
        if best_state is None:
            raise RuntimeError("No valid model was trained.")

        self.model_.load_state_dict(best_state)
        self.model_.eval()

        return self

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    def predict(self, X):

        if not hasattr(self, "model_"):
            raise RuntimeError("Fit the model before prediction.")

        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Invalid input feature dimensions.")

        if not np.isfinite(X).all():
            raise ValueError("Input contains invalid values.")

        if self.scaler_ is not None:
            X = self.scaler_.transform(X)

        X = torch.tensor(
            X,
            dtype=torch.float32,
            device=self.device_,
        )

        self.model_.eval()

        with torch.no_grad():

            predictions = self.model_(X).cpu().numpy()

        predictions = (
            predictions * self.target_std_
            + self.target_mean_
        )

        return predictions
