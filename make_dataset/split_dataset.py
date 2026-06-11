import random
import shutil
from pathlib import Path

"""
功能：
1. 读取 make_dataset/images 里的所有图片
2. 只保留有同名标签 txt 的图片
3. 随机分成 train / val
4. 清空并重新生成 whole_dataset
5. 自动生成 data.yaml

注意：
不会删除原始 images 和 labels
只会清空 whole_dataset 里面旧的划分结果
"""

# ==========================
# 1. 基础路径
# ==========================

BASE_DIR = Path("/home/z/Study/ultralytics/make_dataset")

IMAGE_DIR = BASE_DIR / "images"
LABEL_DIR = BASE_DIR / "labels"

OUT_DIR = BASE_DIR / "whole_dataset"

# ==========================
# 2. 参数设置
# ==========================

train_ratio = 0.75
random_seed = 42

# 是否清空 whole_dataset 旧数据
clear_old = True

# ==========================
# 3. 创建 YOLO 标准目录
# ==========================

train_img_dir = OUT_DIR / "images" / "train"
val_img_dir = OUT_DIR / "images" / "val"
train_label_dir = OUT_DIR / "labels" / "train"
val_label_dir = OUT_DIR / "labels" / "val"

for folder in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
    folder.mkdir(parents=True, exist_ok=True)

# ==========================
# 4. 清空旧的划分结果
# ==========================

if clear_old:
    for folder in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
        for file in folder.glob("*"):
            if file.is_file():
                file.unlink()

# ==========================
# 5. 获取所有图片
# ==========================

image_suffixes = [".jpg", ".jpeg", ".png"]

image_files = []

for suffix in image_suffixes:
    image_files.extend(IMAGE_DIR.glob(f"*{suffix}"))

image_files = sorted(image_files)

print(f"原始图片数量：{len(image_files)}")

if len(image_files) == 0:
    print("没有找到图片，请检查 images 文件夹。")
    exit()

# ==========================
# 6. 只保留有同名标签的图片
# ==========================

valid_images = []

for img_path in image_files:
    label_path = LABEL_DIR / f"{img_path.stem}.txt"

    if label_path.exists():
        valid_images.append(img_path)
    else:
        print(f"跳过无标签图片：{img_path.name}")

print(f"有标签的图片数量：{len(valid_images)}")

if len(valid_images) == 0:
    print("没有找到任何有标签图片，请先标注。")
    exit()

# ==========================
# 7. 打乱并划分 train / val
# ==========================

random.seed(random_seed)
random.shuffle(valid_images)

train_num = int(len(valid_images) * train_ratio)

train_images = valid_images[:train_num]
val_images = valid_images[train_num:]

print(f"训练集图片数量：{len(train_images)}")
print(f"验证集图片数量：{len(val_images)}")

# ==========================
# 8. 复制图片和标签
# ==========================

def copy_data(image_list, img_save_dir, label_save_dir):
    for img_path in image_list:
        label_path = LABEL_DIR / f"{img_path.stem}.txt"

        shutil.copy2(img_path, img_save_dir / img_path.name)
        shutil.copy2(label_path, label_save_dir / label_path.name)

copy_data(train_images, train_img_dir, train_label_dir)
copy_data(val_images, val_img_dir, val_label_dir)

# ==========================
# 9. 生成 data.yaml
# ==========================

classes_file = LABEL_DIR / "classes.txt"

if not classes_file.exists():
    print("错误：没有找到 classes.txt")
    exit()

with open(classes_file, "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines() if line.strip()]

yaml_path = OUT_DIR / "data.yaml"

with open(yaml_path, "w", encoding="utf-8") as f:
    f.write(f"path: {OUT_DIR}\n")
    f.write("train: images/train\n")
    f.write("val: images/val\n")
    f.write(f"nc: {len(class_names)}\n")
    f.write(f"names: {class_names}\n")

print("\n数据集整理完成！")
print(f"数据集路径：{OUT_DIR}")
print(f"配置文件：{yaml_path}")
print(f"类别：{class_names}")