from pathlib import Path
import argparse
import numpy as np
import pandas as pd

from src.data_loader import prepare_splits, CLASS_TO_IDX

PROJECT_ROOT = Path(__file__).resolve().parents[2]

NUM_CLIENTS = 3
RANDOM_STATE = 42


def assign_lesions_to_clients(class_df, rng, alpha):
    """Assign complete lesion groups using Dirichlet proportions."""

    lesion_groups = [
        group.index.to_numpy()
        for _, group in class_df.groupby("lesion_id", sort=False)
    ]

    rng.shuffle(lesion_groups)
    lesion_groups.sort(key=len, reverse=True)

    proportions = rng.dirichlet(
        np.repeat(alpha, NUM_CLIENTS)
    )

    target_counts = proportions * len(class_df)
    current_counts = np.zeros(NUM_CLIENTS, dtype=int)
    client_assignments = [[] for _ in range(NUM_CLIENTS)]

    for lesion_indices in lesion_groups:
        deficits = (
            target_counts - current_counts
        ) / np.maximum(target_counts, 1.0)

        best_score = deficits.max()
        candidates = np.flatnonzero(
            np.isclose(deficits, best_score)
        )

        client_id = int(rng.choice(candidates))

        client_assignments[client_id].extend(
            lesion_indices.tolist()
        )

        current_counts[client_id] += len(lesion_indices)

    return client_assignments


def create_partitions(alpha, output_dir):
    print("\nCREATING NEW FEDERATED PARTITIONS")
    print("=" * 60)
    print("Dirichlet alpha:", alpha)
    print("Output directory:", output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = prepare_splits(
        force_recreate=False
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    required_columns = [
        "image_id", "lesion_id", "label", "dx"
    ]

    for column in required_columns:
        if column not in train_df.columns:
            raise ValueError(
                f"Training data is missing column: {column}"
            )

    if train_df["lesion_id"].isna().any():
        raise ValueError("Missing lesion IDs found.")

    if train_df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs found.")

    labels_per_lesion = (
        train_df.groupby("lesion_id")["label"].nunique()
    )

    if (labels_per_lesion > 1).any():
        raise ValueError("A lesion has multiple class labels.")

    rng = np.random.default_rng(RANDOM_STATE)

    client_indices = [[] for _ in range(NUM_CLIENTS)]

    for class_id in range(len(CLASS_TO_IDX)):
        class_df = train_df[
            train_df["label"] == class_id
        ]

        if class_df.empty:
            raise ValueError(
                f"Class {class_id} missing from training data."
            )

        assignments = assign_lesions_to_clients(
            class_df, rng, alpha
        )

        for client_id, indices in enumerate(assignments):
            client_indices[client_id].extend(indices)

    client_dataframes = []
    all_assigned_indices = []

    for client_id in range(NUM_CLIENTS):
        indices = np.asarray(
            client_indices[client_id], dtype=int
        )

        rng.shuffle(indices)

        client_df = train_df.iloc[indices].copy()

        if client_df.empty:
            raise ValueError(
                f"Hospital {client_id + 1} is empty."
            )

        client_dataframes.append(client_df)
        all_assigned_indices.extend(indices.tolist())

    # Verify every training row is assigned exactly once.
    assert len(all_assigned_indices) == len(train_df)
    assert len(set(all_assigned_indices)) == len(train_df)
    assert set(all_assigned_indices) == set(range(len(train_df)))

    # Verify no lesion is shared between hospitals.
    lesion_sets = [
        set(df["lesion_id"]) for df in client_dataframes
    ]

    for i in range(NUM_CLIENTS):
        for j in range(i + 1, NUM_CLIENTS):
            if lesion_sets[i] & lesion_sets[j]:
                raise AssertionError(
                    f"Lesion overlap between hospitals {i + 1} "
                    f"and {j + 1}."
                )

    val_lesions = set(val_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])

    for client_id, client_df in enumerate(
        client_dataframes, start=1
    ):
        client_lesions = set(client_df["lesion_id"])

        if client_lesions & val_lesions:
            raise AssertionError(
                f"Validation leakage in hospital {client_id}."
            )

        if client_lesions & test_lesions:
            raise AssertionError(
                f"Test leakage in hospital {client_id}."
            )

    # Save only into the requested new directory.
    for client_id, client_df in enumerate(
        client_dataframes, start=1
    ):
        output_file = (
            output_dir / f"client_{client_id}.csv"
        )

        client_df.to_csv(output_file, index=False)

        print(f"\nHOSPITAL {client_id}")
        print("Images:", len(client_df))
        print("Unique lesions:", client_df["lesion_id"].nunique())
        print(
            client_df["dx"]
            .value_counts()
            .reindex(
                ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
                fill_value=0
            )
            .to_string()
        )
        print("Saved:", output_file)

    print("\nPARTITION VERIFICATION")
    print("Every training image assigned exactly once: PASSED")
    print("No duplicate image assignments: PASSED")
    print("No lesion shared between hospitals: PASSED")
    print("No validation leakage: PASSED")
    print("No test leakage: PASSED")
    print("\nOriginal train/validation/test splits preserved.")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/federated_alpha1"
    )

    args = parser.parse_args()

    if args.alpha <= 0:
        raise ValueError("Alpha must be greater than zero.")

    output_dir = PROJECT_ROOT / args.output_dir

    create_partitions(
        alpha=args.alpha,
        output_dir=output_dir
    )


if __name__ == "__main__":
    main()