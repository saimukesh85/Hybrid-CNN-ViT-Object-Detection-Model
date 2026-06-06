# import os
# image_dir = 'archive/VOCtrainval_06-Nov-2007/VOCdevkit/VOC2007/JPEGImages'
# json_file = 'archive/PASCAL_VOC/PASCAL_VOC/pascal_train2007.json'
# from pycocotools.coco import COCO
# coco = COCO(json_file)
# json_images = {img['file_name'] for img in coco.loadImgs(coco.imgs.keys())}
# disk_images = set(os.listdir(image_dir))
# missing = json_images - disk_images
# print(f"Missing images: {missing}")
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras import layers, Model

print("Keras version:", layers.__version__)