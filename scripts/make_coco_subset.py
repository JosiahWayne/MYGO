import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
NUM_IMAGES = 50000
project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data"
raw_coco_dir = data_dir / "raw_coco"
coco_images_dir = raw_coco_dir / "train2017"
ann_path = raw_coco_dir / "annotations" / "captions_train2017.json"
out_images_dir = data_dir / "images"
out_images_dir.mkdir(parents=True, exist_ok=True)
out_jsonl = data_dir / "captions.jsonl"

print("Loading COCO captions from:", ann_path)
with ann_path.open("r", encoding="utf-8") as f:
    ann_data = json.load(f)

images = ann_data["images"]
annotations = ann_data["annotations"]
id2file = {img["id"]: img["file_name"] for img in images}
id2caps = defaultdict(list)
for a in annotations:
    id2caps[a["image_id"]].append(a["caption"])

image_ids = list(id2file.keys())
print("Total images in train2017 annotations:", len(image_ids))
random.seed(0)
if NUM_IMAGES > len(image_ids):
    raise ValueError("NUM_IMAGES > COCO train image number")

selected_ids = random.sample(image_ids, NUM_IMAGES)
print("Selected", len(selected_ids), "images")

with out_jsonl.open("w", encoding="utf-8") as f:
    for img_id in selected_ids:
        file_name = id2file[img_id]
        src = coco_images_dir / file_name
        dst = out_images_dir / file_name
        shutil.copy(src, dst)
        caps = id2caps[img_id]
        caption = caps[0] if caps else ""

        record = {
            "image": f"images/{file_name}",
            "text": caption,
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Done. Images in:", out_images_dir)
print("JSONL file:", out_jsonl)