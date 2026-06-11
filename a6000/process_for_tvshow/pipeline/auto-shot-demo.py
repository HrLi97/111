import os
import torch
from utils import predictions_to_scenes
import sys
sys.path.append("/home/ubuntu/MyFiles/haoran/code/Data_process_talking")
sys.path.append("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/TransNetV2-master/inference-pytorch")
# from transnetv2 import TransNetV2
from transnetv2_pytorch import *

model = TransNetV2()
model.eval()
if torch.cuda.is_available():
    model = model.cuda()

# 2. 指定要处理的视频
video_path = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/test_data/RGZC-01_01-02min.mp4"

# 3. 预测：返回 (frames, single_frame_preds, all_frame_preds)
#    其中 all_frame_preds 是对每一帧是否为切换帧的置信度
_, _, all_frame_preds = model(video_path)

threshold = 0.5
one_hot = (all_frame_preds > threshold).astype(int)

# 5. 转成场景边界列表：[(start0,end0), (start1,end1), …]
scene_list = predictions_to_scenes(one_hot)

# 6. 打印输出
print("Detected scene segments (frame ranges):")
for (start, end) in scene_list:
    print(f"  - from frame {start} to {end}")
