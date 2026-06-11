import os
import cv2
import torch
import numpy as np
from typing import List


def backboneSet(clip_model):
    net, _ = clip.load(clip_model, device='cuda', jit=False)
    return net

# --------------- 1. 引入你的 CLIB-FIQA 相关函数/类 ---------------
# 假设这些函数都已经在你的项目中定义好
#   backboneSet, load_net_param, img_tensor, do_batch, dist_to_score
#   joint_texts, blur_list, occ_list, pose_list, exp_list, ill_list, quality_list
#   blur_map, occ_map, pose_map, exp_map, ill_map

class FaceQualityModel:
    def __init__(self,
                 clip_model_path: str,
                 clip_weights_path: str,
                 joint_texts: List[str],
                 blur_list, occ_list, pose_list, exp_list, ill_list, quality_list):
        """
        clip_model_path: RN50.pt  
        clip_weights_path: CLIB-FIQA_R50.pth  
        joint_texts: 组合所有维度的文本 prompt 列表  
        *_list: 对应每个属性的枚举列表  
        """
        # 加载模型
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = backboneSet(clip_model_path).to(self.device)
        load_net_param(self.model, clip_weights_path)
        self.model.eval()

        # 保存重建 logits 时需要的文本和列表
        self.joint_texts   = joint_texts
        self.blur_list     = blur_list
        self.occ_list      = occ_list
        self.pose_list     = pose_list
        self.exp_list      = exp_list
        self.ill_list      = ill_list
        self.quality_list  = quality_list

    def predict_score(self, img: np.ndarray) -> float:
        # 1) 转成 tensor 并上 cuda
        tensor_data = img_tensor(img).unsqueeze(0).to(self.device)  # [1,3,H,W]

        # 2) 推理，得到 logits_per_image
        with torch.no_grad():
            logits, _ = do_batch(self.model, tensor_data, self.joint_texts)
        # reshape 成 [1, blur, occ, pose, exp, ill, quality]
        L = logits.view(
            -1,
            len(self.blur_list),
            len(self.occ_list),
            len(self.pose_list),
            len(self.exp_list),
            len(self.ill_list),
            len(self.quality_list),
        )

        # 3) 聚合 quality 维度分布：对其他维度求和，得到各 quality bucket 的分数
        logits_quality = L.sum(1).sum(1).sum(1).sum(1).sum(1)  # shape [1, Q]
        # 4) 转成实际分数
        quality_score = dist_to_score(logits_quality).item()  # float

        return quality_score
