"""
Configurable CNN for morphological regression from binary
segmentation masks and numerical features.
"""

import copy

import numpy as np
import torch
import torch.nn as nn

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from torch.utils.data import DataLoader, TensorDataset


DEFAULT_PARAMS = {
    "in_channels": 1,
    "channels": (16, 32, 64),
    "kernel_size": 3,
    "feature_hidden": 16,
    "fusion_hidden": 32,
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
    "device": "auto",
    "random_state": 42,
}


PARAM_GRID = {
    "channels": [
        (8, 16, 32),
        (16, 32, 64),
        (32, 64, 128),
    ],
    "kernel_size": [3, 5],
    "feature_hidden": [16, 32],
    "fusion_hidden": [32, 64],
    "learning_rate": [0.0003, 0.001],
    "dropout": [0.0, 0.2],
}


# ============================================================
# CNN architecture
# ============================================================

class MaskCNNNetwork(nn.Module):

    def __init__(
        self,
        num_features,
        in_channels=1,
        channels=(16, 32, 64),
        kernel_size=3,
        feature_hidden=16,
        fusion_hidden=32,
        dropout=0.0,
    ):
        super().__init__()

        if not channels:
            raise ValueError("Provide at least one CNN block.")

        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be positive and odd.")

        layers = []
        previous_channels = in_channels

        for out_channels in channels:

            layers.extend([
                nn.Conv2d(
                    previous_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                ),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])

            previous_channels = out_channels

        layers.extend([
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        ])

        self.mask_encoder = nn.Sequential(*layers)

        self.feature_encoder = nn.Sequential(
            nn.Linear(num_features, feature_hidden),
            nn.ReLU(),
        )

        fusion_layers = [
            nn.Linear(
                channels[-1] + feature_hidden,
                fusion_hidden,
            ),
            nn.ReLU(),
        ]

        if dropout > 0:
            fusion_layers.append(nn.Dropout(dropout))

        fusion_layers.append(
            nn.Linear(fusion_hidden, 1)
        )

        self.regressor = nn.Sequential(*fusion_layers)

    def forward(self, masks, features):

        visual = self.mask_encoder(masks)

        numerical = self.feature_encoder(features)

        combined = torch.cat(
            [visual, numerical],
            dim=1,
        )

        return self.regressor(combined).squeeze(-1)


# ============================================================
# Regression estimator
# ============================================================

class MaskCNN(RegressorMixin, BaseEstimator):

    def __init__(
        self,
        in_channels=1,
        channels=(16, 32, 64),
        kernel_size=3,
        feature_hidden=16,
        fusion_hidden=32,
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
        device="auto",
        random_state=42,
    ):

        self.in_channels = in_channels
        self.channels = channels
        self.kernel_size = kernel_size
        self.feature_hidden = feature_hidden
        self.fusion_hidden = fusion_hidden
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
    # Loss and optimizer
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
    # Input preparation
    # --------------------------------------------------------

    def _prepare_inputs(self, X):

        masks, features = X

        masks = torch.as_tensor(masks).cpu()

        features = np.asarray(
            features,
            dtype=np.float32,
        )

        # Convert (N, H, W) into (N, 1, H, W)
        if masks.ndim == 3:
            masks = masks.unsqueeze(1)

        if masks.ndim != 4:
            raise ValueError(
                "Masks must have shape (N, C, H, W) "
                "or (N, H, W)."
            )

        if masks.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} mask channels."
            )

        min_size = 2 ** len(self.channels)

        if min(masks.shape[-2:]) < min_size:
            raise ValueError(
                "Mask dimensions are too small "
                "for the selected CNN architecture."
            )

        if features.ndim != 2:
            raise ValueError("Features must be a 2D array.")

        if len(masks) != len(features) or len(masks) == 0:
            raise ValueError("Invalid number of samples.")

        if not np.isfinite(features).all():
            raise ValueError(
                "Numerical features contain invalid values."
            )

        if masks.is_floating_point():
            if not torch.isfinite(masks).all():
                raise ValueError("Masks contain invalid values.")

        # Masks must already be binary or normalized.
        # Accept both [0, 1] and conventional [0, 255].
        minimum = masks.min().item()
        maximum = masks.max().item()

        if minimum < 0 or maximum > 255:
            raise ValueError("Invalid mask pixel values.")

        if maximum > 1:

            if not torch.all((masks == 0) | (masks == 255)):
                raise ValueError(
                    "Provide binary masks in [0, 1] "
                    "or {0, 255}."
                )

            masks = masks > 0

        return masks, features

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    def _make_loader(
        self,
        masks,
        features,
        targets=None,
        shuffle=False,
    ):

        tensors = [
            masks,
            torch.as_tensor(features, dtype=torch.float32),
        ]

        if targets is not None:
            tensors.append(
                torch.as_tensor(
                    targets,
                    dtype=torch.float32,
                )
            )

        dataset = TensorDataset(*tensors)

        generator = torch.Generator()
        generator.manual_seed(self.random_state)

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            generator=generator,
            pin_memory=self.device_.type == "cuda",
            num_workers=0,
        )

    # --------------------------------------------------------
    # Training or validation epoch
    # --------------------------------------------------------

    def _run_epoch(
        self,
        loader,
        criterion,
        optimizer=None,
    ):

        training = optimizer is not None

        self.model_.train(training)

        total_loss = 0.0
        absolute_error = 0.0
        squared_error = 0.0
        count = 0

        with torch.set_grad_enabled(training):

            for masks, features, targets in loader:

                masks = masks.to(
                    self.device_,
                    dtype=torch.float32,
                    non_blocking=True,
                )

                features = features.to(self.device_)
                targets = targets.to(self.device_)

                if training:
                    optimizer.zero_grad(set_to_none=True)

                predictions = self.model_(
                    masks,
                    features,
                )

                loss = criterion(
                    predictions,
                    targets,
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite training loss."
                    )

                if training:
                    loss.backward()
                    optimizer.step()

                errors = predictions.detach() - targets

                total_loss += loss.item() * len(targets)

                absolute_error += (
                    errors.abs().sum().item()
                )

                squared_error += (
                    errors.square().sum().item()
                )

                count += targets.numel()

        return {
            "loss": total_loss / count,
            "mae": absolute_error / count,
            "rmse": np.sqrt(squared_error / count),
        }

    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------

    def fit(self, X, y, X_val=None, y_val=None):

        torch.manual_seed(self.random_state)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        self.device_ = self._get_device()

        masks, features = self._prepare_inputs(X)

        y = np.asarray(
            y,
            dtype=np.float32,
        ).reshape(-1)

        if len(y) != len(features):
            raise ValueError("Invalid target dimensions.")

        if (X_val is None) != (y_val is None):
            raise ValueError(
                "Provide both X_val and y_val."
            )

        # Internal validation when none is supplied
        if X_val is None:

            train_idx, val_idx = train_test_split(
                np.arange(len(y)),
                test_size=self.validation_fraction,
                random_state=self.random_state,
            )

            train_masks = masks[train_idx]
            val_masks = masks[val_idx]

            train_features = features[train_idx]
            val_features = features[val_idx]

            y_train = y[train_idx]
            y_val = y[val_idx]

        else:

            train_masks = masks
            train_features = features
            y_train = y

            val_masks, val_features = (
                self._prepare_inputs(X_val)
            )

            y_val = np.asarray(
                y_val,
                dtype=np.float32,
            ).reshape(-1)

        if len(val_features) != len(y_val):
            raise ValueError("Invalid validation dimensions.")

        if train_features.shape[1] != val_features.shape[1]:
            raise ValueError("Feature dimensions do not match.")

        if not np.isfinite(y_train).all():
            raise ValueError("Invalid training targets.")

        if not np.isfinite(y_val).all():
            raise ValueError("Invalid validation targets.")

        self.n_features_in_ = train_features.shape[1]

        # Fit numerical scaler on training data only
        self.scaler_ = None

        if self.standardize:

            self.scaler_ = StandardScaler()

            train_features = self.scaler_.fit_transform(
                train_features
            )

            val_features = self.scaler_.transform(
                val_features
            )

        train_loader = self._make_loader(
            train_masks,
            train_features,
            y_train,
            shuffle=True,
        )

        val_loader = self._make_loader(
            val_masks,
            val_features,
            y_val,
            shuffle=False,
        )

        # Initialize network
        self.model_ = MaskCNNNetwork(
            num_features=self.n_features_in_,
            in_channels=self.in_channels,
            channels=self.channels,
            kernel_size=self.kernel_size,
            feature_hidden=self.feature_hidden,
            fusion_hidden=self.fusion_hidden,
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

            train_metrics = self._run_epoch(
                train_loader,
                criterion,
                optimizer,
            )

            val_metrics = self._run_epoch(
                val_loader,
                criterion,
            )

            val_mae = val_metrics["mae"]

            self.history_.append({
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "train_mae": train_metrics["mae"],
                "val_mae": val_mae,
                "val_rmse": val_metrics["rmse"],
            })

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

        if best_state is None:
            raise RuntimeError("No valid model was trained.")

        # Restore best validation checkpoint
        self.model_.load_state_dict(best_state)
        self.model_.eval()

        return self

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    def predict(self, X):

        if not hasattr(self, "model_"):
            raise RuntimeError("Fit the model before prediction.")

        masks, features = self._prepare_inputs(X)

        if features.shape[1] != self.n_features_in_:
            raise ValueError("Invalid feature dimensions.")

        if self.scaler_ is not None:

            features = self.scaler_.transform(
                features
            )

        loader = self._make_loader(
            masks,
            features,
            shuffle=False,
        )

        outputs = []

        self.model_.eval()

        with torch.no_grad():

            for masks, features in loader:

                masks = masks.to(
                    self.device_,
                    dtype=torch.float32,
                    non_blocking=True,
                )

                features = features.to(self.device_)

                predictions = self.model_(
                    masks,
                    features,
                )

                outputs.append(
                    predictions.cpu().numpy()
                )

        return np.concatenate(outputs)
