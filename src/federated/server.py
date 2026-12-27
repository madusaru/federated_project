
from pathlib import Path
import argparse
import json

import flwr as fl
import pandas as pd
import torch

from src.data_loader import (
    TRAIN_FILE,
    NUM_CLASSES,
    calculate_class_weights
)
from src.model import build_model


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "centralized_resnet18_full_finetuned.pth"
)

NUM_ROUNDS = 5
NUM_CLIENTS = 3
SERVER_ADDRESS = "127.0.0.1:8080"

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]


# --------------------------------------------------
# 2. GLOBAL CLASS WEIGHTS
# --------------------------------------------------

def calculate_global_class_weights():

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training metadata not found: {TRAIN_FILE}"
        )

    train_df = pd.read_csv(TRAIN_FILE)

    weights = torch.sqrt(
        calculate_class_weights(train_df)
    )

    weights = weights / weights.mean()

    result = weights.tolist()

    if len(result) != NUM_CLASSES:
        raise ValueError(
            "Incorrect number of class weights."
        )

    print("\nSHARED GLOBAL CLASS WEIGHTS")

    for name, weight in zip(CLASS_NAMES, result):
        print(f"{name}: {weight:.6f}")

    return result


# --------------------------------------------------
# 3. CLIENT TRAINING CONFIGURATION
# --------------------------------------------------

def fit_config(server_round, class_weights):

    return {
        "server_round": server_round,
        "class_weights": json.dumps(class_weights)
    }


# --------------------------------------------------
# 4. SAVE GLOBAL MODEL
# --------------------------------------------------

def save_global_model(
    parameters,
    server_round,
    class_weights,
    global_model_path
):

    model = build_model(pretrained=False)

    state_dict = model.state_dict()

    if len(parameters) != len(state_dict):
        raise ValueError(
            "Aggregated parameter count does not match model."
        )

    new_state_dict = {
        key: torch.as_tensor(
            value,
            dtype=state_dict[key].dtype
        )
        for key, value in zip(
            state_dict.keys(),
            parameters
        )
    }

    model.load_state_dict(
        new_state_dict,
        strict=True
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": "ResNet18",
        "training_type": "Federated Learning - FedAvg",
        "num_clients": NUM_CLIENTS,
        "communication_rounds": server_round,
        "class_weights": class_weights
    }

    global_model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(
        checkpoint,
        global_model_path
    )

    print(
        f"\nGlobal model saved after round {server_round}"
    )

    print("Checkpoint:", global_model_path)


# --------------------------------------------------
# 5. FEDAVG STRATEGY
# --------------------------------------------------

class SaveGlobalModelStrategy(fl.server.strategy.FedAvg):

    def __init__(
        self,
        class_weights,
        global_model_path,
        **kwargs
    ):

        self.class_weights = class_weights
        self.global_model_path = global_model_path

        super().__init__(**kwargs)

    def aggregate_fit(
        self,
        server_round,
        results,
        failures
    ):

        if failures:
            print(
                f"Round {server_round}: "
                f"{len(failures)} client failure(s)."
            )

        aggregated_parameters, aggregated_metrics = (
            super().aggregate_fit(
                server_round,
                results,
                failures
            )
        )

        if aggregated_parameters is not None:

            arrays = fl.common.parameters_to_ndarrays(
                aggregated_parameters
            )

            save_global_model(
                arrays,
                server_round,
                self.class_weights,
                self.global_model_path
            )

        return aggregated_parameters, aggregated_metrics


# --------------------------------------------------
# 6. MAIN SERVER
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Federated Skin Cancer Classification Server"
    )

    parser.add_argument(
        "--experiment",
        type=str,
        choices=["original", "alpha1", "alpha5"],
        default="original"
    )

    args = parser.parse_args()

    # Select separate checkpoint for each experiment.
    if args.experiment == "original":

        global_model_path = (
            PROJECT_ROOT
            / "models"
            / "federated_global_model.pth"
        )

    elif args.experiment == "alpha1":

        global_model_path = (
            PROJECT_ROOT
            / "models"
            / "federated_global_model_alpha1.pth"
        )

    else:

        global_model_path = (
            PROJECT_ROOT
            / "models"
            / "federated_global_model_alpha5.pth"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Initial model not found: {MODEL_PATH}"
        )

    print("\nEXPERIMENT:", args.experiment)

    print("\nLoading centralized ResNet-18 checkpoint...")

    model = build_model(pretrained=False)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    initial_parameters = [
        value.detach().cpu().numpy()
        for value in model.state_dict().values()
    ]

    class_weights = calculate_global_class_weights()

    strategy = SaveGlobalModelStrategy(
        class_weights=class_weights,
        global_model_path=global_model_path,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        accept_failures=False,
        initial_parameters=fl.common.ndarrays_to_parameters(
            initial_parameters
        ),
        on_fit_config_fn=lambda server_round: fit_config(
            server_round,
            class_weights
        )
    )

    print("\nSTARTING FEDERATED LEARNING SERVER")
    print("=" * 50)

    print("Experiment:", args.experiment)
    print("Number of hospitals:", NUM_CLIENTS)
    print("Communication rounds:", NUM_ROUNDS)
    print("Aggregation: FedAvg")
    print("Class weighting: Shared global weights")
    print("Local epochs: 2")
    print("Output checkpoint:", global_model_path)

    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(
            num_rounds=NUM_ROUNDS
        ),
        strategy=strategy
    )

    print("\nFEDERATED TRAINING COMPLETED!")

    print("Global model saved at:", global_model_path)


if __name__ == "__main__":
    main()
