"""
Configurable ResNet18 for morphological regression
from RGB photographs and numerical features.
"""

import copy

import numpy as np
import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader, TensorDataset

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


DEFAULT_PARAMS = {
    "pretrained": True,
    "feature_hidden": 16,
    "fusion_hidden": 64,
    "dropout": 0.0,
    "loss": "mae",
    "optimizer": "adam",
    "learning_rate": 0.001,
    "backbone_lr": 0.00001,
    "weight_decay": 0.0,
    "batch_size": 32,
    "head_epochs": 10,
    "max_epochs": 100,
    "fine_tune": True,
    "freeze_bn": True,
    "patience": 10,
    "min_delta": 0.0,
    "validation_fraction": 0.15,
    "standardize": True,
    "normalize_images": True,
    "device": "auto",
    "random_state": 42,
}


PARAM_GRID = {
    "learning_rate": [0.0003, 0.001],
    "backbone_lr": [0.00001],
    "batch_size": [16, 32],
}


# ============================================================
# ResNet18 architecture
# ============================================================

class ResNet18Network(nn.Module):

    def __init__(
        self,
        num_features,
        pretrained=True,
        feature_hidden=16,
        fusion_hidden=64,
        dropout=0.0,
    ):
        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = resnet18(weights=weights)

        visual_dim = self.backbone.fc.in_features

        # Remove the original classification layer
        self.backbone.fc = nn.Identity()

        # Numerical feature branch
        self.feature_encoder = nn.Sequential(
            nn.Linear(num_features, feature_hidden),
            nn.ReLU(),
        )

        # Fusion and regression
        fusion_layers = [
            nn.Linear(
                visual_dim + feature_hidden,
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

    def forward(self, images, features):

        visual = self.backbone(images)

        numerical = self.feature_encoder(features)

        combined = torch.cat(
            [visual, numerical],
            dim=1,
        )

        return self.regressor(combined).squeeze(-1)

    def freeze_backbone(self):

        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_last_block(self):

        self.freeze_backbone()

        for param in self.backbone.layer4.parameters():
            param.requires_grad = True


# ============================================================
# Regression estimator
# ============================================================

class ResNet18(RegressorMixin, BaseEstimator):

    def __init__(
        self,
        pretrained=True,
        feature_hidden=16,
        fusion_hidden=64,
        dropout=0.0,
        loss="mae",
        optimizer="adam",
        learning_rate=0.001,
        backbone_lr=0.00001,
        weight_decay=0.0,
        batch_size=32,
        head_epochs=10,
        max_epochs=100,
        fine_tune=True,
        freeze_bn=True,
        patience=10,
        min_delta=0.0,
        validation_fraction=0.15,
        standardize=True,
        normalize_images=True,
        device="auto",
        random_state=42,
    ):

        self.pretrained = pretrained
        self.feature_hidden = feature_hidden
        self.fusion_hidden = fusion_hidden
        self.dropout = dropout
        self.loss = loss
        self.optimizer = optimizer
        self.learning_rate = learning_rate
        self.backbone_lr = backbone_lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.head_epochs = head_epochs
        self.max_epochs = max_epochs
        self.fine_tune = fine_tune
        self.freeze_bn = freeze_bn
        self.patience = patience
        self.min_delta = min_delta
        self.validation_fraction = validation_fraction
        self.standardize = standardize
        self.normalize_images = normalize_images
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
    # Loss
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

        head_parameters = (
            list(self.model_.feature_encoder.parameters())
            + list(self.model_.regressor.parameters())
        )

        parameter_groups = [
            {
                "params": head_parameters,
                "lr": self.learning_rate,
            }
        ]

        backbone_parameters = [
            p for p in self.model_.backbone.parameters()
            if p.requires_grad
        ]

        if backbone_parameters:

            parameter_groups.append({
                "params": backbone_parameters,
                "lr": self.backbone_lr,
            })

        return optimizers[self.optimizer](
            parameter_groups,
            weight_decay=self.weight_decay,
        )

    # --------------------------------------------------------
    # Input preparation
    # --------------------------------------------------------

    def _prepare_inputs(self, X):

        images, features = X

        images = torch.as_tensor(images).cpu()

        features = np.asarray(
            features,
            dtype=np.float32,
        )

        if images.ndim != 4:
            raise ValueError("Images must be a 4D array.")

        # Convert NHWC to NCHW if necessary
        if images.shape[1] != 3 and images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2)

        if images.shape[1] != 3:
            raise ValueError("Expected RGB images.")

        if features.ndim != 2:
            raise ValueError("Features must be a 2D array.")

        if len(images) != len(features) or len(images) == 0:
            raise ValueError("Invalid number of samples.")

        if not np.isfinite(features).all():
            raise ValueError("Invalid numerical features.")

        if images.dtype != torch.uint8:

            if not images.is_floating_point():
                raise ValueError(
                    "Images must be uint8 or floating point."
                )

            if not torch.isfinite(images).all():
                raise ValueError("Invalid image values.")

            if images.min().item() < 0:
                raise ValueError("Negative image values.")

            if images.max().item() > 1:
                raise ValueError(
                    "Floating-point images must be in [0, 1]."
                )

        return images, features

    # --------------------------------------------------------
    # Image normalization
    # --------------------------------------------------------

    def _prepare_image_batch(self, images):

        is_uint8 = images.dtype == torch.uint8

        images = images.to(
            self.device_,
            dtype=torch.float32,
            non_blocking=True,
        )

        if is_uint8:
            images = images / 255.0

        if self.normalize_images:

            images = (
                images - self.image_mean_
            ) / self.image_std_

        return images

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    def _make_loader(
        self,
        images,
        features,
        targets=None,
        shuffle=False,
    ):

        tensors = [
            images,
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
            num_workers=0,
            pin_memory=self.device_.type == "cuda",
        )

    # --------------------------------------------------------
    # Training mode
    # --------------------------------------------------------

    def _set_training_mode(self, phase):

        self.model_.train()

        # Frozen backbone must remain in evaluation mode.
        self.model_.backbone.eval()

        if phase == "fine_tuning":
            self.model_.backbone.layer4.train()

        elif phase == "full_training":
            self.model_.backbone.train()

        # Stabilize BatchNorm with small batches.
        if self.freeze_bn:

            for module in self.model_.backbone.modules():

                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

    # --------------------------------------------------------
    # Training or validation epoch
    # --------------------------------------------------------

    def _run_epoch(
        self,
        loader,
        criterion,
        optimizer=None,
        phase="head",
    ):

        training = optimizer is not None

        if training:
            self._set_training_mode(phase)
        else:
            self.model_.eval()

        total_loss = 0.0
        absolute_error = 0.0
        squared_error = 0.0
        count = 0

        with torch.set_grad_enabled(training):

            for images, features, targets in loader:

                images = self._prepare_image_batch(images)

                features = features.to(self.device_)
                targets = targets.to(self.device_)

                if training:
                    optimizer.zero_grad(set_to_none=True)

                predictions = self.model_(
                    images,
                    features,
                )

                loss = criterion(
                    predictions,
                    targets,
                )

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss.")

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
    # Training phase
    # --------------------------------------------------------

    def _train_phase(
        self,
        train_loader,
        val_loader,
        criterion,
        epochs,
        phase,
    ):

        optimizer = self._get_optimizer()

        phase_best_mae = float("inf")
        best_reference = float("inf")

        phase_best_state = None
        stale_epochs = 0

        for _ in range(epochs):

            epoch = len(self.history_) + 1

            train_metrics = self._run_epoch(
                train_loader,
                criterion,
                optimizer,
                phase,
            )

            val_metrics = self._run_epoch(
                val_loader,
                criterion,
            )

            val_mae = val_metrics["mae"]

            self.history_.append({
                "epoch": epoch,
                "phase": phase,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "train_mae": train_metrics["mae"],
                "val_mae": val_mae,
                "val_rmse": val_metrics["rmse"],
            })

            # Best checkpoint within the current phase
            if val_mae < phase_best_mae:

                phase_best_mae = val_mae

                phase_best_state = copy.deepcopy(
                    self.model_.state_dict()
                )

            # Best checkpoint across all phases
            if val_mae < self.best_val_mae_:

                self.best_val_mae_ = val_mae
                self.best_epoch_ = epoch
                self.best_phase_ = phase

                self.best_state_ = copy.deepcopy(
                    self.model_.state_dict()
                )

            # Early stopping within the current phase
            if val_mae < best_reference - self.min_delta:

                best_reference = val_mae
                stale_epochs = 0

            else:

                stale_epochs += 1

            if stale_epochs >= self.patience:
                break

        if phase_best_state is not None:

            self.model_.load_state_dict(
                phase_best_state
            )

    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------

    def fit(self, X, y, X_val=None, y_val=None):

        if self.max_epochs < 1 or self.patience < 1:
            raise ValueError(
                "max_epochs and patience must be positive."
            )

        if self.batch_size < 1 or self.min_delta < 0:
            raise ValueError("Invalid training parameters.")

        if self.pretrained and self.fine_tune:

            if not 1 <= self.head_epochs < self.max_epochs:
                raise ValueError(
                    "head_epochs must be between 1 "
                    "and max_epochs - 1."
                )

        torch.manual_seed(self.random_state)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        self.device_ = self._get_device()

        images, features = self._prepare_inputs(X)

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

        # Internal validation split
        if X_val is None:

            train_idx, val_idx = train_test_split(
                np.arange(len(y)),
                test_size=self.validation_fraction,
                random_state=self.random_state,
            )

            train_images = images[train_idx]
            val_images = images[val_idx]

            train_features = features[train_idx]
            val_features = features[val_idx]

            y_train = y[train_idx]
            y_val = y[val_idx]

        else:

            train_images = images
            train_features = features
            y_train = y

            val_images, val_features = (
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

        # Numerical standardization
        self.scaler_ = None

        if self.standardize:

            self.scaler_ = StandardScaler()

            train_features = self.scaler_.fit_transform(
                train_features
            )

            val_features = self.scaler_.transform(
                val_features
            )

        # ImageNet normalization constants
        self.image_mean_ = torch.tensor(
            [0.485, 0.456, 0.406],
            device=self.device_,
        ).view(1, 3, 1, 1)

        self.image_std_ = torch.tensor(
            [0.229, 0.224, 0.225],
            device=self.device_,
        ).view(1, 3, 1, 1)

        # DataLoaders
        train_loader = self._make_loader(
            train_images,
            train_features,
            y_train,
            shuffle=True,
        )

        val_loader = self._make_loader(
            val_images,
            val_features,
            y_val,
            shuffle=False,
        )

        # Network initialization
        self.model_ = ResNet18Network(
            num_features=self.n_features_in_,
            pretrained=self.pretrained,
            feature_hidden=self.feature_hidden,
            fusion_hidden=self.fusion_hidden,
            dropout=self.dropout,
        ).to(self.device_)

        criterion = self._get_loss()

        self.history_ = []

        self.best_val_mae_ = float("inf")
        self.best_epoch_ = 0
        self.best_phase_ = None
        self.best_state_ = None

        if self.pretrained:

            # ================================================
            # PHASE 1: Frozen backbone
            # ================================================

            self.model_.freeze_backbone()

            phase_epochs = (
                self.head_epochs
                if self.fine_tune
                else self.max_epochs
            )

            self._train_phase(
                train_loader,
                val_loader,
                criterion,
                epochs=phase_epochs,
                phase="head",
            )

            # ================================================
            # PHASE 2: Fine-tuning of layer4
            # ================================================

            if self.fine_tune:

                self.model_.unfreeze_last_block()

                remaining_epochs = (
                    self.max_epochs - len(self.history_)
                )

                self._train_phase(
                    train_loader,
                    val_loader,
                    criterion,
                    epochs=remaining_epochs,
                    phase="fine_tuning",
                )

        else:

            # Train the entire backbone from scratch.
            for param in self.model_.backbone.parameters():
                param.requires_grad = True

            self._train_phase(
                train_loader,
                val_loader,
                criterion,
                epochs=self.max_epochs,
                phase="full_training",
            )

        if self.best_state_ is None:
            raise RuntimeError("No valid model was trained.")

        # Restore the best checkpoint across both phases.
        self.model_.load_state_dict(self.best_state_)
        self.best_state_ = None

        self.model_.eval()

        return self

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    def predict(self, X):

        if not hasattr(self, "best_epoch_") or self.best_epoch_ == 0:
            raise RuntimeError("Fit the model before prediction.")

        images, features = self._prepare_inputs(X)

        if features.shape[1] != self.n_features_in_:
            raise ValueError("Invalid feature dimensions.")

        if self.scaler_ is not None:

            features = self.scaler_.transform(
                features
            )

        loader = self._make_loader(
            images,
            features,
            shuffle=False,
        )

        outputs = []

        self.model_.eval()

        with torch.no_grad():

            for images, features in loader:

                images = self._prepare_image_batch(
                    images
                )

                features = features.to(self.device_)

                predictions = self.model_(
                    images,
                    features,
                )

                outputs.append(
                    predictions.cpu().numpy()
                )

        return np.concatenate(outputs)
