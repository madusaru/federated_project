
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import GroupShuffleSplit


# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "HAM10000"
METADATA_FILE = DATASET_DIR / "HAM10000_metadata.csv"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_FILE = PROCESSED_DIR / "train.csv"
VAL_FILE = PROCESSED_DIR / "val.csv"
TEST_FILE = PROCESSED_DIR / "test.csv"

IMAGE_SIZE = 224
BATCH_SIZE = 16
RANDOM_STATE = 42

NUM_WORKERS = 0

CLASS_TO_IDX = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6
}

NUM_CLASSES = len(CLASS_TO_IDX)

# ImageNet normalization values used with ResNet-18
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


# --------------------------------------------------
# 2. IMAGE TRANSFORMATIONS
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# --------------------------------------------------
# 3. DATASET CLASS
# --------------------------------------------------

class HAM10000Dataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = row["image_path"]
        label = int(row["label"])

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


# --------------------------------------------------
# 4. LOAD METADATA AND FIND IMAGE PATHS
# --------------------------------------------------

def load_metadata():

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    metadata = pd.read_csv(METADATA_FILE)

    required_columns = ["image_id", "lesion_id", "dx"]

    for column in required_columns:
        if column not in metadata.columns:
            raise ValueError(
                f"Required metadata column missing: {column}"
            )

    image_folders = [
        DATASET_DIR / "HAM10000_images_part_1",
        DATASET_DIR / "HAM10000_images_part_2"
    ]

    image_paths = {}

    for folder in image_folders:

        if not folder.exists():
            raise FileNotFoundError(
                f"Image folder not found: {folder}"
            )

        for image_path in folder.glob("*.jpg"):
            image_paths[image_path.stem] = str(image_path.resolve())

    metadata["image_path"] = metadata["image_id"].map(image_paths)

    missing_images = metadata["image_path"].isna().sum()

    if missing_images > 0:
        raise FileNotFoundError(
            f"{missing_images} images are missing from the dataset."
        )

    metadata["label"] = metadata["dx"].map(CLASS_TO_IDX)

    if metadata["label"].isna().any():
        raise ValueError("Unknown skin-lesion category found.")

    metadata["label"] = metadata["label"].astype(int)

    print(f"Total images loaded: {len(metadata)}")

    return metadata


# --------------------------------------------------
# 5. CREATE LEAKAGE-FREE TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

def prepare_splits(force_recreate=False):

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if (
        not force_recreate
        and TRAIN_FILE.exists()
        and VAL_FILE.exists()
        and TEST_FILE.exists()
    ):

        print("Existing dataset splits found.")

        return (
            pd.read_csv(TRAIN_FILE),
            pd.read_csv(VAL_FILE),
            pd.read_csv(TEST_FILE)
        )

    metadata = load_metadata()

    # First split: 85% remaining, 15% testing
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=RANDOM_STATE
    )

    train_val_indices, test_indices = next(
        first_split.split(
            metadata,
            groups=metadata["lesion_id"]
        )
    )

    train_val = metadata.iloc[train_val_indices].copy()
    test_df = metadata.iloc[test_indices].copy()

    # Second split: approximately 70% training, 15% validation
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.1764705882,
        random_state=RANDOM_STATE
    )

    train_indices, val_indices = next(
        second_split.split(
            train_val,
            groups=train_val["lesion_id"]
        )
    )

    train_df = train_val.iloc[train_indices].copy()
    val_df = train_val.iloc[val_indices].copy()

    # Verify that no lesion appears in multiple splits
    train_groups = set(train_df["lesion_id"])
    val_groups = set(val_df["lesion_id"])
    test_groups = set(test_df["lesion_id"])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    # Save the splits for consistent future experiments
    train_df.to_csv(TRAIN_FILE, index=False)
    val_df.to_csv(VAL_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print("\nDataset splits created successfully!")

    return train_df, val_df, test_df


# --------------------------------------------------
# 6. CALCULATE CLASS WEIGHTS
# --------------------------------------------------

def calculate_class_weights(train_df):

    counts = np.bincount(
        train_df["label"].to_numpy(),
        minlength=NUM_CLASSES
    )

    if np.any(counts == 0):
        missing = [
            name
            for name, index in CLASS_TO_IDX.items()
            if counts[index] == 0
        ]

        raise ValueError(
            f"Some classes are absent from training data: {missing}"
        )

    weights = len(train_df) / (NUM_CLASSES * counts)

    return torch.tensor(weights, dtype=torch.float32)


# --------------------------------------------------
# 7. CREATE DATA LOADERS
# --------------------------------------------------

def create_dataloaders(
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    force_recreate=False
):

    train_df, val_df, test_df = prepare_splits(
        force_recreate=force_recreate
    )

    train_dataset = HAM10000Dataset(
        train_df,
        transform=train_transform
    )

    val_dataset = HAM10000Dataset(
        val_df,
        transform=eval_transform
    )

    test_dataset = HAM10000Dataset(
        test_df,
        transform=eval_transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    class_weights = calculate_class_weights(train_df)

    print("\nDATASET SUMMARY")
    print("------------------------------")
    print(f"Training images:   {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    print(f"Testing images:    {len(test_dataset)}")
    print(f"Number of classes: {NUM_CLASSES}")
    print(f"Batch size:        {batch_size}")
    print("\nClass weights:")
    print(class_weights)

    return (
        train_loader,
        val_loader,
        test_loader,
        class_weights
    )


# --------------------------------------------------
# 8. TEST THE DATA LOADER
# --------------------------------------------------

if __name__ == "__main__":

    train_loader, val_loader, test_loader, weights = (
        create_dataloaders()
    )

    images, labels = next(iter(train_loader))

    print("\nDATA LOADER TEST PASSED!")
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Sample labels:", labels[:10].tolist())
