import os
import json
import random
import shutil

# Paths
SOURCE_DIR = r"D:\microPlastic ROBOFLOW SEG DATA\microplastic-final.coco-segmentation\train"
ANNOTATION_FILE = os.path.join(SOURCE_DIR, "_annotations.coco.json")

OUTPUT_DIR = "data"

# Create folders
for folder in ["train", "valid", "test"]:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

# Load COCO
with open(ANNOTATION_FILE) as f:
    coco = json.load(f)

images = coco["images"]
annotations = coco["annotations"]
categories = coco["categories"]

# Shuffle images
random.shuffle(images)

# Split ratios
train_split = int(0.7 * len(images))
val_split = int(0.9 * len(images))

train_imgs = images[:train_split]
val_imgs = images[train_split:val_split]
test_imgs = images[val_split:]

def create_split(imgs, split_name):
    img_ids = {img["id"] for img in imgs}
    split_annotations = [ann for ann in annotations if ann["image_id"] in img_ids]

    split_coco = {
        "images": imgs,
        "annotations": split_annotations,
        "categories": categories
    }

    split_path = os.path.join(OUTPUT_DIR, split_name)

    # Save JSON
    with open(os.path.join(split_path, "_annotations.coco.json"), "w") as f:
        json.dump(split_coco, f)

    # Copy images
    for img in imgs:
        src = os.path.join(SOURCE_DIR, img["file_name"])
        dst = os.path.join(split_path, img["file_name"])
        shutil.copy(src, dst)

# Create splits
create_split(train_imgs, "train")
create_split(val_imgs, "valid")
create_split(test_imgs, "test")

print("Dataset split completed!")