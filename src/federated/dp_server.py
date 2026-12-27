
from pathlib import Path
import json

import flwr as fl
import torch

from src.data_loader import NUM_CLASSES
from src.federated.dp_model import build_dp_model


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

NUM_CLIENTS = 3
NUM_ROUNDS = 5

SERVER_ADDRESS = "127.0.0.1:8080"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "models"
    / "federated_global_model_dp.pth"
)

CLASS_NAMES = [
    "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
]


# --------------------------------------------------
# 2. PUBLIC, DATA-INDEPENDENT CLASS WEIGHTS
# --------------------------------------------------

def calculate_global_class_weights():

    # Uniform weights do not use private training labels.
    weights = [1.0] * NUM_CLASSES

    print("\nUNIFORM CLASS WEIGHTS")

    for name, weight in zip(CLASS_NAMES, weights):
        print(f"{name}: {weight:.4f}")

    return weights


# --------------------------------------------------
# 3. CLIENT TRAINING CONFIGURATION
# --------------------------------------------------

def fit_config(server_round, class_weights):

    return {
        "server_round": server_round,
        "class_weights": json.dumps(class_weights)
    }


# --------------------------------------------------
# 4. SAVE AGGREGATED MODEL
# --------------------------------------------------

def save_global_model(
    parameters,
    server_round,
    class_weights
):

    model = build_dp_model(checkpoint_path=None)

    state_dict = model.state_dict()

    if len(parameters) != len(state_dict):
        raise ValueError(
            "Aggregated parameter count does not match DP model."
        )

    new_state_dict = {}

    for key, value in zip(state_dict.keys(), parameters):

        tensor = torch.as_tensor(
            value,
            dtype=state_dict[key].dtype
        )

        if tensor.shape != state_dict[key].shape:
            raise ValueError(
                f"Parameter shape mismatch: {key}"
            )

        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"Non-finite aggregated parameter: {key}"
            )

        new_state_dict[key] = tensor

    model.load_state_dict(
        new_state_dict,
        strict=True
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_name": "ResNet18",
        "training_type": (
            "Differentially Private Federated Learning - FedAvg"
        ),
        "privacy_mechanism": "DP-SGD",
        "privacy_accountant": "RDP",
        "num_clients": NUM_CLIENTS,
        "communication_rounds": server_round,
        "class_weights": class_weights
    }

    torch.save(checkpoint, OUTPUT_PATH)

    print("\nDP GLOBAL MODEL SAVED")
    print("Round:", server_round)
    print("Checkpoint:", OUTPUT_PATH)


# --------------------------------------------------
# 5. CUSTOM FEDAVG STRATEGY
# --------------------------------------------------

class DPFedAvgStrategy(fl.server.strategy.FedAvg):

    def __init__(
        self,
        class_weights,
        **kwargs
    ):

        self.class_weights = class_weights

        super().__init__(**kwargs)

    def aggregate_fit(
        self,
        server_round,
        results,
        failures
    ):

        print("\n" + "=" * 55)
        print("DP FEDAVG AGGREGATION")
        print("Round:", server_round)
        print("Successful clients:", len(results))
        print("Failures:", len(failures))
        print("=" * 55)

        for client_proxy, fit_res in results:

            metrics = fit_res.metrics

            print(
                f"Hospital {metrics.get('client_id')} | "
                f"Epsilon: {metrics.get('epsilon')} | "
                f"Delta: {metrics.get('delta')}"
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
                self.class_weights
            )

        return aggregated_parameters, aggregated_metrics


# --------------------------------------------------
# 6. MAIN SERVER
# --------------------------------------------------

def main():

    print("\nSTARTING DIFFERENTIALLY PRIVATE FL SERVER")
    print("=" * 55)

    model = build_dp_model()

    initial_parameters = [
        value.detach().cpu().numpy()
        for value in model.state_dict().values()
    ]

    print(
        "Initial model parameter arrays:",
        len(initial_parameters)
    )

    class_weights = calculate_global_class_weights()

    strategy = DPFedAvgStrategy(
        class_weights=class_weights,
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

    print("\nEXPERIMENT CONFIGURATION")
    print("Clients:", NUM_CLIENTS)
    print("Communication rounds:", NUM_ROUNDS)
    print("Aggregation: FedAvg")
    print("Privacy mechanism: DP-SGD")
    print("Privacy accountant: RDP")
    print("Class weights: Uniform")
    print("Output:", OUTPUT_PATH)

    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(
            num_rounds=NUM_ROUNDS
        ),
        strategy=strategy
    )

    print("\nDP FEDERATED TRAINING COMPLETED")


if __name__ == "__main__":
    main()
