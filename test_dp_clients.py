
import gc

from src.federated.dp_client import DPHospitalClient

for hospital_id in [1, 2, 3]:

    print("\n" + "=" * 55)
    print(f"TESTING HOSPITAL {hospital_id}")
    print("=" * 55)

    client = DPHospitalClient(
        client_id=hospital_id,
        partition_dir="data/federated"
    )

    epsilon = client.privacy_engine.get_epsilon(
        delta=client.target_delta
    )

    print("Initialization: SUCCESS")
    print("Dataset size:", len(client.dataset))
    print("Initial epsilon:", epsilon)
    print("Delta:", client.target_delta)
    print(
        "Noise multiplier:",
        client.private_optimizer.noise_multiplier
    )

    del client
    gc.collect()

print("\nALL THREE HOSPITAL CLIENTS INITIALIZED SUCCESSFULLY")
