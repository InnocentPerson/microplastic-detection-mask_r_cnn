import json
import os

files = [
    "data/train/_annotations.coco.json",
    "data/valid/_annotations.coco.json",
    "data/test/_annotations.coco.json"
]

for file_path in files:
    if not os.path.exists(file_path):
        continue

    with open(file_path, "r") as f:
        data = json.load(f)

    for ann in data["annotations"]:
        bbox = ann["bbox"]

        # If bbox is string
        if isinstance(bbox, str):
            bbox = bbox.replace("[", "").replace("]", "")
            bbox = bbox.split(",")

        # Convert ALL values to float
        ann["bbox"] = [float(x) for x in bbox]

    with open(file_path, "w") as f:
        json.dump(data, f)

    print(f"Fixed: {file_path}")

print("ALL FIXED ✅")