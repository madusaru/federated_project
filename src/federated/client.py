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

from src.data_loader import HAM10000Dataset, NUM_CLASSES
from src.model import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOCAL_EPOCHS = 2
BATCH_SIZE = 16
SERVER_ADDRESS = "127.0.0.1:8080"
DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]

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


class HospitalClient(fl.client.NumPyClient):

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

        if "label" not in self.data.columns:
            raise ValueError("CSV has no label column.")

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

        self.model = build_model(pretrained=False).to(DEVICE)

        print("\nHOSPITAL CLIENT INITIALIZED")
        print("=" * 40)
        print("Hospital ID:", client_id)
        print("Partition directory:", partition_dir)
        print("Training images:", len(self.dataset))
        print("Device:", DEVICE)

    def get_parameters(self, config):
        return [
            value.detach().cpu().numpy()
            for value in self.model.state_dict().values()
        ]

    def set_parameters(self, parameters):

        state_dict = self.model.state_dict()

        if len(parameters) != len(state_dict):
            raise ValueError(
                "Received parameter count does not match model."
            )

        new_state_dict = {
            key: torch.as_tensor(
                value,
                dtype=state_dict[key].dtype
            )
            for key, value in zip(state_dict.keys(), parameters)
        }

        self.model.load_state_dict(
            new_state_dict,
            strict=True
        )

    def fit(self, parameters, config):

        server_round = config.get("server_round", 0)

        print("\n" + "=" * 50)
        print(
            f"HOSPITAL {self.client_id} | "
            f"FEDERATED ROUND {server_round}"
        )
        print("=" * 50)

        self.set_parameters(parameters)

        if "class_weights" not in config:
            raise ValueError(
                "Shared global class weights were not received."
            )

        weights = json.loads(config["class_weights"])

        if len(weights) != NUM_CLASSES:
            raise ValueError("Incorrect number of class weights.")

        class_weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=DEVICE
        )

        if not torch.isfinite(class_weights).all():
            raise ValueError("Invalid class weights.")

        if (class_weights <= 0).any():
            raise ValueError("Class weights must be positive.")

        criterion = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=0.05
        )

        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=1e-5,
            weight_decay=0.0001
        )

        self.model.train()

        for epoch in range(LOCAL_EPOCHS):

            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in self.loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE).long()

                optimizer.zero_grad()

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * images.size(0)

                predictions = torch.argmax(outputs, dim=1)

                correct += (
                    predictions == labels
                ).sum().item()

                total += labels.size(0)

            epoch_loss = running_loss / max(total, 1)
            epoch_accuracy = correct / max(total, 1)

            print(
                f"Hospital {self.client_id} | "
                f"Epoch {epoch + 1}/{LOCAL_EPOCHS} | "
                f"Loss: {epoch_loss:.4f} | "
                f"Accuracy: {epoch_accuracy:.4f}"
            )

        return (
            self.get_parameters({}),
            len(self.dataset),
            {
                "client_id": self.client_id,
                "local_epochs": LOCAL_EPOCHS
            }
        )

    def evaluate(self, parameters, config):
        return 0.0, len(self.dataset), {}


def main():

    parser = argparse.ArgumentParser()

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

    print("\nCONNECTING HOSPITAL CLIENT")
    print("=" * 40)

    client = HospitalClient(
        args.client_id,
        args.partition_dir
    )

    fl.client.start_client(
        server_address=SERVER_ADDRESS,
        client=client.to_client()
    )


if __name__ == "__main__":
    main()