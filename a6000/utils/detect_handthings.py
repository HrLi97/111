import logging

import numpy as np
import torch
import groundingdino.datasets.transforms as T
from PIL import Image

from groundingdino.util.utils import get_phrases_from_posmap


def preprocess_image(resized_frame: np.ndarray) -> torch.Tensor:
    """
    处理 NumPy 格式的图像，使其符合 Grounding DINO 的输入要求。
    :param resized_frame: 视频帧，NumPy 格式，值范围 [0, 255]。
    :return: 符合 Grounding DINO 输入需求的 Tensor，格式为 [1, 3, H, W]。
    """
    # 定义预处理流水线
    transform = T.Compose(
        [
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
    )

    image_pil = Image.fromarray(resized_frame.astype('uint8')).convert("RGB")
    image_transformed, _ = transform(image_pil, None)
    return image_transformed.unsqueeze(0)

def detect_handthings(resized_frame,handtings_model,TEXT_PROMPT,BOX_TRESHOLD,TEXT_TRESHOLD):
    resized_frame_tensor = preprocess_image(resized_frame)
    # print(resized_frame_tensor, "11111")
    # resized_frame_tensor = torch.from_numpy(resized_frame).permute(2, 0, 1).unsqueeze(0).float()
    # print(resized_frame_tensor,"123321")
    # boxes, logits, phrases = predict(
    #     model=handtings_model,
    #     image=resized_frame_tensor,
    #     caption=TEXT_PROMPT,
    #     box_threshold=BOX_TRESHOLD,
    #     text_threshold=TEXT_TRESHOLD
    # )

    outputs = handtings_model(resized_frame_tensor, captions=[TEXT_PROMPT])

    prediction_logits = outputs["pred_logits"].cpu().sigmoid()[
        0]  # prediction_logits.shape = (nq, 256)
    prediction_boxes = outputs["pred_boxes"].cpu()[0]

    mask = prediction_logits.max(dim=1)[0] > BOX_TRESHOLD
    logits = prediction_logits[mask]
    boxes = prediction_boxes[mask]

    tokenizer = handtings_model.tokenizer
    tokenized = tokenizer(TEXT_PROMPT)
    phrases = [
        get_phrases_from_posmap(logit > TEXT_TRESHOLD, tokenized, tokenizer).replace('.', '')
        for logit in logits
    ]
    h, w = resized_frame.shape[:2]
    boxes = (boxes * torch.tensor([w, h, w, h])).int().tolist()

    return phrases, boxes, logits


def detect_handthings_yolo(frame, model, target_classes, conf_threshold=0.5):
    """
    使用 YOLOv10 模型检测手持物体。
    :param frame: 输入的图像帧。
    :param model: YOLOv10 模型实例。
    :param target_classes: 要检测的类别列表（如手持物体的类别）。
    :param conf_threshold: 置信度阈值。
    :return: 手持物体检测框和类别信息。
    """
    obj_data = model.predict(frame, save=False)
    detected_boxes = []
    detected_phrases = []
    detected_scores = []

    for result in obj_data:
        boxes = result.boxes.xyxy.cpu().numpy()  # 获取检测框坐标
        classes = result.boxes.cls.cpu().numpy()  # 获取类别索引
        scores = result.boxes.conf.cpu().numpy()  # 获取置信度
        names = result.names  # 获取类别名称

        # 筛选目标类别和置信度
        for box, class_id, score in zip(boxes, classes, scores):
            if names[int(class_id)] in target_classes :
                detected_boxes.append(box.tolist())
                detected_phrases.append(names[int(class_id)])
                detected_scores.append(score)

    return detected_boxes, detected_phrases, detected_scores



