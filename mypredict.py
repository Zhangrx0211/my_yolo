from ultralytics import YOLO

"""
用模型预测图片
"""

model = YOLO(r"/home/z/Study/ultralytics/runs/detect/train2/weights/best.pt") #用yolov8n.pt模型进行预测


print(model.task) #查看模型的任务类型，默认为检测任务
print(model.names) #查看可以预测的东西的名字，默认为80类物体
#预测图片并保存结果
model.predict(
    #source = "/home/z/Study/ultralytics/make_dataset/images", #预测目标(文件路径视频/图片都可以)
    source=0, #如果是1则使用电脑摄像头进行预测，0手机虚拟摄像头
    conf=0.6,      # 提高置信度，减少误检
    #save=True, #保存一下预测结果
    #show=False, #不用立刻显示结果

    save=False,
    show=True, 
    
    #save_txt=True, #保存预测结果的txt文件
)
