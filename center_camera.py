from ultralytics import YOLO
import cv2

"""
第二阶段：摄像头实时检测 + 提取目标中心点

效果：
1. 打开摄像头
2. 实时检测 mouse / cup
3. 画出检测框
4. 画出中心点
5. 输出中心点像素坐标 u, v
"""

# ==========================
# 1. 加载自己训练好的模型
# ==========================

model = YOLO("/home/z/Study/ultralytics/runs/detect/train7/weights/best.pt")

# ==========================
# 2. 摄像头编号
# ==========================

# 电脑前置摄像头你之前一般是 source=1
# 手机摄像头 / Iriun 可能是 0
# 不行就改成 0、1、2 试
CAMERA_ID = 0

# 置信度阈值
CONF = 0.6

# ==========================
# 3. 打开摄像头
# ==========================

cap = cv2.VideoCapture(CAMERA_ID)

if not cap.isOpened():
    print("摄像头打开失败，请检查 CAMERA_ID 是否正确。")
    print("可以在终端运行：v4l2-ctl --list-devices 查看摄像头编号")
    exit()

# 可以设置摄像头分辨率
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("摄像头已打开")
print("按 q 键退出程序")

frame_id = 0

# ==========================
# 4. 实时读取摄像头画面
# ==========================

while True:
    ret, frame = cap.read()

    if not ret:
        print("读取摄像头画面失败")
        break

    frame_id += 1

    # ==========================
    # 5. YOLO 预测当前帧
    # ==========================

    results = model.predict(
        source=frame,
        conf=CONF,
        imgsz=640,
        device=0,
        verbose=False
    )

    result = results[0]

    # 生成带检测框的画面
    annotated_frame = result.plot()

    boxes = result.boxes

    # ==========================
    # 6. 提取每个目标的中心点
    # ==========================

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            # 检测框坐标：左上角 x1,y1，右下角 x2,y2
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # 类别编号
            cls_id = int(box.cls[0])

            # 置信度
            conf = float(box.conf[0])

            # 类别名称
            name = model.names[cls_id]

            # 计算中心点
            u = int((x1 + x2) / 2)
            v = int((y1 + y2) / 2)

            # 在画面上画中心点
            cv2.circle(annotated_frame, (u, v), 6, (0, 0, 255), -1)

            # 在画面上写中心点坐标
            text = f"{name} center=({u},{v})"
            cv2.putText(
                annotated_frame,
                text,
                (u + 10, v - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            # 不要每一帧都刷屏，隔 10 帧打印一次
            if frame_id % 10 == 0:
                print("类别：", name)
                print("置信度：", round(conf, 3))
                print("检测框坐标：", int(x1), int(y1), int(x2), int(y2))
                print("中心点坐标 u, v：", u, v)
                print("----------------------")

    # ==========================
    # 7. 显示实时检测画面
    # ==========================

    cv2.imshow("YOLO Camera Center Detection", annotated_frame)

    # 按 q 退出
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================
# 8. 释放资源
# ==========================

cap.release()
cv2.destroyAllWindows()

print("程序结束")