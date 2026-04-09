import os
from detectron2.engine import DefaultTrainer
from detectron2.config import get_cfg
from detectron2.data.datasets import register_coco_instances
from detectron2 import model_zoo

# Register dataset
register_coco_instances("micro_train", {}, "data/train/_annotations.coco.json", "data/train")
register_coco_instances("micro_val", {}, "data/valid/_annotations.coco.json", "data/valid")

cfg = get_cfg()
cfg.merge_from_file(
    model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
)

cfg.DATALOADER.NUM_WORKERS = 0 # Set to 0 for Windows to avoid issues with multiprocessing

cfg.DATASETS.TRAIN = ("micro_train",)
cfg.DATASETS.TEST = ("micro_val",)

cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
)

cfg.SOLVER.IMS_PER_BATCH = 2
cfg.SOLVER.BASE_LR = 0.00025
cfg.SOLVER.MAX_ITER = 500

cfg.MODEL.ROI_HEADS.NUM_CLASSES = 4

cfg.OUTPUT_DIR = "./models"
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()