
from pathlib import Path
import argparse
import json

import flwr as fl
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import transforms

from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant

from src.data_loader import HAM10000Dataset, NUM_CLASSES
from src.federated.dp_model import build_dp_model


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SERVER_ADDRESS = "127.0.0.1:8080"

DEVICE = torch.device("cpu")

NUM_CLIENTS = 3
NUM_ROUNDS = 5

LOCAL_EPOCHS = 2
TOTAL_EPOCHS = NUM_ROUNDS * LOCAL_EPOCHS

BATCH_SIZE = 16

TARGET_EPSILON = 8.0
MAX_GRAD_NORM = 1.0

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]


# --------------------------------------------------
# 2. EXPANDED RDP ACCOUNTANT ORDERS
# --------------------------------------------------

# Extend the default RDP order range to improve
# epsilon estimation and noise calibration.

RDPAccountant.DEFAULT_ALPHAS = (
    [x / 10 for x in range(11, 110)]
    + list(range(12, 129))
)


# --------------------------------------------------
# 3. IMAGE TRANSFORMATIONS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 4. DIFFERENTIALLY PRIVATE HOSPITAL CLIENT
# --------------------------------------------------

class DPHospitalClient(fl.client.NumPyClient):

    def __init__(self, client_id, partition_dir):

        self.client_id = client_id

        csv_path = (
            PROJECT_ROOT
            / partition_dir
            / f"client_{client_id}.csv"
        )

        if not csv_path.exists():
            raise FileNotFoundError(
                f"Hospital CSV not found: {csv_path}"
            )

        self.data = pd.read_csv(csv_path)

        if self.data.empty:
            raise ValueError("Hospital dataset is empty.")

        required_columns = ["image_path", "label"]

        for column in required_columns:
            if column not in self.data.columns:
                raise ValueError(
                    f"Missing required column: {column}"
                )

        if self.data["image_path"].isnull().any():
            raise ValueError("Missing image paths found.")

        if self.data["label"].isnull().any():
            raise ValueError("Missing labels found.")

        self.dataset = HAM10000Dataset(
            self.data,
            transform=train_transform
        )

        self.loader = DataLoader(
            self.dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        )

        # Build ImageNet-initialized Opacus-compatible model.
        self.model = build_dp_model().to(DEVICE)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=1e-5,
            weight_decay=0.0001
        )

        # Record-level privacy: one image is one privacy unit.
        self.target_delta = 1.0 / len(self.dataset)

        # RDP accountant with expanded orders.
        self.privacy_engine = PrivacyEngine(
            accountant="rdp",
            secure_mode=False
        )

        (
            self.private_model,
            self.private_optimizer,
            self.private_loader
        ) = self.privacy_engine.make_private_with_epsilon(
            module=self.model,
            optimizer=self.optimizer,
            data_loader=self.loader,
            target_epsilon=TARGET_EPSILON,
            target_delta=self.target_delta,
            epochs=TOTAL_EPOCHS,
            max_grad_norm=MAX_GRAD_NORM,
            poisson_sampling=True
        )

        print("\nDP HOSPITAL CLIENT INITIALIZED")
        print("=" * 50)
        print("Hospital ID:", self.client_id)
        print("Training images:", len(self.dataset))
        print("Device:", DEVICE)
        print("Target epsilon:", TARGET_EPSILON)
        print("Target delta:", self.target_delta)
        print("Local epochs per round:", LOCAL_EPOCHS)
        print("Total planned local epochs:", TOTAL_EPOCHS)
        print("Maximum gradient norm:", MAX_GRAD_NORM)
        print("Poisson sampling: Enabled")
        print("Privacy accountant: RDP")
        print("Expanded RDP orders:", len(RDPAccountant.DEFAULT_ALPHAS))
        print("Maximum RDP order:", max(RDPAccountant.DEFAULT_ALPHAS))
        print("Secure RNG:", self.privacy_engine.secure_mode)

    # --------------------------------------------------
    # 5. RECEIVE GLOBAL PARAMETERS
    # --------------------------------------------------

    def set_parameters(self, parameters):

        wrapped_state = self.private_model.state_dict()

        keys = list(wrapped_state.keys())

        if len(parameters) != len(keys):
            raise ValueError(
                "Received parameter count does not match "
                "the private model."
            )

        new_state = {}

        for key, value in zip(keys, parameters):

            tensor = torch.as_tensor(
                value,
                dtype=wrapped_state[key].dtype,
                device=DEVICE
            )

            if tensor.shape != wrapped_state[key].shape:
                raise ValueError(
                    f"Shape mismatch for parameter: {key}"
                )

            if not torch.isfinite(tensor).all():
                raise ValueError(
                    f"Non-finite parameter received: {key}"
                )

            new_state[key] = tensor

        self.private_model.load_state_dict(
            new_state,
            strict=True
        )

    # --------------------------------------------------
    # 6. SEND MODEL PARAMETERS
    # --------------------------------------------------

    def get_parameters(self, config):

        return [
            value.detach().cpu().numpy()
            for value in self.private_model.state_dict().values()
        ]

    # --------------------------------------------------
    # 7. LOCAL DIFFERENTIALLY PRIVATE TRAINING
    # --------------------------------------------------

    def fit(self, parameters, config):

        server_round = int(
            config.get("server_round", 0)
        )

        print("\n" + "=" * 55)
        print(
            f"HOSPITAL {self.client_id} | "
            f"DP FEDERATED ROUND {server_round}"
        )
        print("=" * 55)

        self.set_parameters(parameters)

        if "class_weights" not in config:
            raise ValueError(
                "Global class weights were not received."
            )

        weights = json.loads(
            config["class_weights"]
        )

        if len(weights) != NUM_CLASSES:
            raise ValueError(
                "Incorrect number of class weights."
            )

        class_weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=DEVICE
        )

        if not torch.isfinite(class_weights).all():
            raise ValueError("Invalid class weights.")

        if (class_weights <= 0).any():
            raise ValueError(
                "Class weights must be positive."
            )

        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=0.05
        )

        self.private_model.train()

        for epoch in range(LOCAL_EPOCHS):

            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in self.private_loader:

                if images.size(0) == 0:
                    continue

                images = images.to(DEVICE)
                labels = labels.to(DEVICE).long()

                self.private_optimizer.zero_grad()

                outputs = self.private_model(images)

                loss = criterion(outputs, labels)

                loss.backward()

                self.private_optimizer.step()

                batch_size = labels.size(0)

                running_loss += (
                    loss.item() * batch_size
                )

                predictions = torch.argmax(
                    outputs,
                    dim=1
                )

                correct += (
                    predictions == labels
                ).sum().item()

                total += batch_size

            epoch_loss = running_loss / max(total, 1)
            epoch_accuracy = correct / max(total, 1)

            print(
                f"Hospital {self.client_id} | "
                f"Epoch {epoch + 1}/{LOCAL_EPOCHS} | "
                f"Loss: {epoch_loss:.4f} | "
                f"Accuracy: {epoch_accuracy:.4f}"
            )

        epsilon = self.privacy_engine.get_epsilon(
            delta=self.target_delta
        )

        print("\nPRIVACY ACCOUNTING")
        print("-" * 40)
        print("Hospital:", self.client_id)
        print("Completed round:", server_round)
        print(f"Current epsilon: {epsilon:.6f}")
        print(f"Delta: {self.target_delta:.8f}")
        print(f"Target epsilon: {TARGET_EPSILON:.6f}")

        return (
            self.get_parameters({}),
            len(self.dataset),
            {
                "client_id": self.client_id,
                "local_epochs": LOCAL_EPOCHS,
                "epsilon": float(epsilon),
                "delta": float(self.target_delta)
            }
        )

    # --------------------------------------------------
    # 8. EVALUATION PLACEHOLDER
    # --------------------------------------------------

    def evaluate(self, parameters, config):

        return 0.0, len(self.dataset), {}


# --------------------------------------------------
# 9. CLIENT ENTRY POINT
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Differentially Private Skin Cancer FL Client"
    )

    parser.add_argument(
        "--client_id",
        type=int,
        required=True,
        choices=[1, 2, 3]
    )

    parser.add_argument(
        "--partition_dir",
        type=str,
        default="data/federated"
    )

    args = parser.parse_args()

    print("\nSTARTING DIFFERENTIALLY PRIVATE HOSPITAL")
    print("=" * 50)

    client = DPHospitalClient(
        client_id=args.client_id,
        partition_dir=args.partition_dir
    )

    fl.client.start_client(
        server_address=SERVER_ADDRESS,
        client=client.to_client()
    )


if __name__ == "__main__":
    main()
