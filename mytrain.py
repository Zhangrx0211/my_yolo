from ultralytics import YOLO

"""
把数据集(***.yaml)喂给模型(yolov8n.pt)进行训练
"""



if __name__ == "__main__":
    model = YOLO(r"yolov8n.pt") #用yolov8n.pt模型进行训练

    #开启训练
    model.train(
        data=r"/home/z/Study/ultralytics/make_dataset/whole_dataset/data.yaml", #训练数据集的路径
        epochs=200, #训练的轮数
        imgsz=640, #训练图片的大小
        batch=-1, #训练的批次大小（可以选择-1系统自动计算合适的参数）
        cache=False, #不使用缓存加速训练，ram使用内存缓存
        workers=2, #打包数据的线程数，0表示不使用多线程，1表示使用单线程，2表示使用双线程，以此类推
    )