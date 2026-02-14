import os
import shutil
import xml.etree.ElementTree as ET
import random
from pathlib import Path
from tqdm import tqdm

# Paths
# Adjust these paths based on your actual directory structure found via list_dir
base_dir = r"d:\Vigilo\fire-hazard-detection"
image_source_dir = os.path.join(base_dir, "Datacluster Fire and Smoke Sample", "Datacluster Fire and Smoke Sample")
xml_source_dir = os.path.join(base_dir, "Annotations", "Annotations")

dataset_dir = os.path.join(base_dir, "datasets", "fire_data")
images_train_dir = os.path.join(dataset_dir, "images", "train")
images_val_dir = os.path.join(dataset_dir, "images", "val")
labels_train_dir = os.path.join(dataset_dir, "labels", "train")
labels_val_dir = os.path.join(dataset_dir, "labels", "val")

# Classes
classes = ["fire"]

# Create directories
for d in [images_train_dir, images_val_dir, labels_train_dir, labels_val_dir]:
    os.makedirs(d, exist_ok=True)

def convert_box(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def convert_xml_annotation(xml_file, output_path):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    with open(output_path, 'w') as out_file:
        for obj in root.iter('object'):
            difficult = obj.find('difficult').text
            cls = obj.find('name').text
            if cls not in classes or int(difficult) == 1:
                continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
            bb = convert_box((w, h), b)
            out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')

# Get list of images
image_files = [f for f in os.listdir(image_source_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
random.shuffle(image_files)

# Split
split_ratio = 0.8
train_count = int(len(image_files) * split_ratio)
train_files = image_files[:train_count]
val_files = image_files[train_count:]

print(f"Total images: {len(image_files)}")
print(f"Training: {len(train_files)}")
print(f"Validation: {len(val_files)}")

def process_files(files, img_dest, lbl_dest):
    for filename in tqdm(files):
        # Image
        src_img_path = os.path.join(image_source_dir, filename)
        dst_img_path = os.path.join(img_dest, filename)
        shutil.copy(src_img_path, dst_img_path)

        # Annotation
        xml_filename = os.path.splitext(filename)[0] + ".xml"
        src_xml_path = os.path.join(xml_source_dir, xml_filename)
        dst_lbl_path = os.path.join(lbl_dest, os.path.splitext(filename)[0] + ".txt")

        if os.path.exists(src_xml_path):
            convert_xml_annotation(src_xml_path, dst_lbl_path)
        else:
            print(f"Warning: Annotation not found for {filename}")

print("Processing training set...")
process_files(train_files, images_train_dir, labels_train_dir)

print("Processing validation set...")
process_files(val_files, images_val_dir, labels_val_dir)

print("Dataset preparation complete.")
