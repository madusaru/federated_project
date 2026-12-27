
import os
import pandas as pd

# Dataset location
DATA_DIR = "data/raw/HAM10000"
METADATA_PATH = os.path.join(DATA_DIR, "HAM10000_metadata.csv")

# Read metadata
df = pd.read_csv(METADATA_PATH)

# Find all image files in both folders
image_files = set()

for root, dirs, files in os.walk(DATA_DIR):
    for file in files:
        if file.lower().endswith(".jpg"):
            image_files.add(os.path.splitext(file)[0])

# Compare image IDs with metadata
metadata_ids = set(df["image_id"].astype(str))

missing_images = metadata_ids - image_files
extra_images = image_files - metadata_ids

print("Total metadata records:", len(metadata_ids))
print("Total JPG images:", len(image_files))
print("Missing images:", len(missing_images))
print("Extra images:", len(extra_images))

if not missing_images and not extra_images:
    print("\nDATASET VERIFICATION PASSED!")
else:
    print("\nDATASET VERIFICATION NEEDS ATTENTION.")
