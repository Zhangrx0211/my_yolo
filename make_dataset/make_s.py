import random
import shutil
from pathlib import Path

# ==========================================
# 功能：
# 从 images 文件夹中随机挑一小部分图片
# 80% 放到 s_dataset/images/train
# 20% 放到 s_dataset/images/val
# 只处理图片，不处理标签
# ==========================================

# 当前脚本所在目录：make_dataset
base_dir = Path(__file__).resolve().parent

# 原始图片目录
image_dir = base_dir / "images"

# 输出数据集目录
out_dir = base_dir / "s_dataset"

# 输出训练集和验证集图片目录
train_dir = out_dir / "images" / "train"
val_dir = out_dir / "images" / "val"

# 创建目录
train_dir.mkdir(parents=True, exist_ok=True)
val_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# 你主要改这里
# ==========================================

# 总共随机挑多少张图片
total_select = 50

# 训练集比例
train_ratio = 0.8

# 是否清空之前划分好的图片
clear_old = True

# ==========================================
# 清空旧图片
# ==========================================

if clear_old:
    for folder in [train_dir, val_dir]:
        for file in folder.glob("*"):
            if file.is_file():
                file.unlink()

# ==========================================
# 读取图片
# ==========================================

image_types = [".jpg", ".jpeg", ".png"]

all_images = []

for file in image_dir.iterdir():
    if file.suffix.lower() in image_types:
        all_images.append(file)

all_images = sorted(all_images)

print("原始图片总数：", len(all_images))

if len(all_images) == 0:
    print("没有找到图片，请检查 images 文件夹。")
    exit()

# 如果图片总数少于 total_select，就全部使用
if len(all_images) < total_select:
    total_select = len(all_images)

# ==========================================
# 随机选择一部分图片
# ==========================================

random.seed(42)
selected_images = random.sample(all_images, total_select)

# 再打乱一次
random.shuffle(selected_images)

train_num = int(total_select * train_ratio)

train_images = selected_images[:train_num]
val_images = selected_images[train_num:]

print("本次选择图片数量：", total_select)
print("训练集图片数量：", len(train_images))
print("验证集图片数量：", len(val_images))

# ==========================================
# 复制图片
# ==========================================

for img in train_images:
    shutil.copy2(img, train_dir / img.name)

for img in val_images:
    shutil.copy2(img, val_dir / img.name)

print("\n图片划分完成！")
print("训练集路径：", train_dir)
print("验证集路径：", val_dir)