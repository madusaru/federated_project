
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

print("=" * 50)
print("T2 - BOUNDARY TEST")
print("=" * 50)

# Locate the HAM10000 dataset
project_root = Path(__file__).resolve().parent
dataset_path = project_root / "data" / "raw" / "HAM10000"

image_paths = list(dataset_path.rglob("*.jpg"))

if not image_paths:
    raise FileNotFoundError(
        f"No HAM10000 JPG images found in {dataset_path}"
    )

image_path = image_paths[0]

print("\nInput image:", image_path.name)

# Define image preprocessing
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Load and preprocess image
with Image.open(image_path) as image:
    print("Original image size:", image.size)

    image = image.convert("RGB")
    tensor = image_transform(image)

# Validate output
print("Processed tensor shape:", tensor.shape)

assert tensor.shape == (3, 224, 224)
assert torch.isfinite(tensor).all()

print("\nPASS: Image resized to 224 x 224.")
print("PASS: RGB channels correctly processed.")
print("PASS: Tensor dimensions are correct.")
print("\nT2 BOUNDARY TEST COMPLETED SUCCESSFULLY!")
