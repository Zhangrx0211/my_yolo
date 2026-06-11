import cv2
from pathlib import Path
from tqdm import tqdm

# ==================================================
# 功能：
# 自动处理 videos 文件夹里的所有视频
# 每个视频按固定帧率抽帧
# 图片保存到 images 文件夹
#
# 重点：
# 如果某个视频已经切过图片，就自动跳过
#
# 例如：
# 001.mp4 已经生成过 001_00001.jpg、001_00002.jpg
# 再次运行时会自动跳过 001.mp4
#
# 新增 004.mp4 后，只会处理 004.mp4
# ==================================================


# ==================================================
# 1. 路径设置
# ==================================================

# 当前 extract.py 所在文件夹
# /home/z/Study/ultralytics/make_dataset
BASE_DIR = Path(__file__).resolve().parent

# 视频文件夹
VIDEO_DIR = BASE_DIR / "videos"

# 图片保存文件夹
IMAGE_DIR = BASE_DIR / "images"

# 如果 images 文件夹不存在，就自动创建
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. 抽帧参数
# ==================================================

# 每秒抽几张图片
# 3 表示每秒抽 3 张
extract_fps = 3

# 支持的视频格式
video_suffixes = [".mp4", ".avi", ".mov", ".mkv"]


# ==================================================
# 3. 查找 videos 文件夹里的所有视频
# ==================================================

video_files = []

for file in VIDEO_DIR.iterdir():
    if file.suffix.lower() in video_suffixes:
        video_files.append(file)

video_files = sorted(video_files)

print("视频文件夹：", VIDEO_DIR)
print("图片保存文件夹：", IMAGE_DIR)
print("找到视频数量：", len(video_files))

if len(video_files) == 0:
    print("没有找到视频，请把视频放到 videos 文件夹里。")
    exit()


# ==================================================
# 4. 逐个视频抽帧
# ==================================================

for video_path in video_files:
    print("\n====================================")
    print("准备处理视频：", video_path.name)

    # 视频名，不带后缀
    # 例如 004.mp4 -> 004
    video_name = video_path.stem

    # ==================================================
    # 重点：检查这个视频之前是否已经抽过帧
    # 如果 images 中已经存在 004_*.jpg，就跳过 004.mp4
    # ==================================================
    existing_images = list(IMAGE_DIR.glob(f"{video_name}_*.jpg"))

    if len(existing_images) > 0:
        print(f"跳过 {video_path.name}，因为已经存在 {len(existing_images)} 张图片。")
        continue

    print("开始处理视频：", video_path.name)

    # 打开视频
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("无法打开视频：", video_path)
        continue

    # 获取视频帧率
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    # 获取视频总帧数
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("视频帧率：", video_fps)
    print("视频总帧数：", total_frames)

    # 计算每隔多少帧保存一张图片
    # 例如视频 30fps，extract_fps=3
    # 就是每隔 10 帧保存一张
    frame_interval = int(round(video_fps / extract_fps))

    # 防止异常情况
    if frame_interval <= 0:
        frame_interval = 1

    print("每隔", frame_interval, "帧保存一张图片")

    frame_id = 0
    save_id = 1

    # 开始读取视频帧
    with tqdm(total=total_frames, desc=f"处理 {video_path.name}") as pbar:
        while True:
            ret, frame = cap.read()

            # ret=False 表示视频读取结束
            if not ret:
                break

            # 每隔 frame_interval 帧保存一张图片
            if frame_id % frame_interval == 0:
                image_name = f"{video_name}_{save_id:05d}.jpg"
                image_path = IMAGE_DIR / image_name

                cv2.imwrite(str(image_path), frame)

                save_id += 1

            frame_id += 1
            pbar.update(1)

    # 释放视频
    cap.release()

    print("视频处理完成：", video_path.name)
    print("本次保存图片数量：", save_id - 1)

print("\n全部视频处理完成！")