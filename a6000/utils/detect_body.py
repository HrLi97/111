'''
输入frame+模型
输出body框？
'''
import logging
import os
import sys
import torch
import onnxruntime as ort
import cv2
import numpy as np

'''
给予yolo的person检测方法
:param frame
:param model
:return: person的检测框
'''

CLASS_NAMES = {
    0: 'person',
    1: 'surfboard',
    2: 'tennis racket',
    3: 'bottle',
    4: 'wine glass',
    5: 'cup',
    6: 'fork',
    7: 'knife',
    8: 'spoon',
    9: 'bowl',
    10: 'broccoli',
    11: 'cell phone',
    12: 'book',
    13: 'clock',
    14: 'vase',
    15: 'scissors',
    16: 'toothbrush'
}

# def extract_bbox_yolo(frame, model, frame_idx, visualize=False, output_dir=None):
#     """
#     使用YOLO模型检测人体，并可视化结果。
#     """
#     obj_data = model.predict(frame, save=False,device="cuda:0",conf=0.4,half=True)
#     person_boxes = []
#     score = 0
#
#     for result in obj_data:
#         boxes = result.boxes.xyxy.cpu().numpy()
#         classes = result.boxes.cls.cpu().numpy()
#         scores = result.boxes.conf.cpu().numpy()
#         names = result.names
#
#         for box, class_id, score in zip(boxes, classes, scores):
#             if names[int(class_id)] == "person" and score > 0.6:
#                 person_boxes.append(box.tolist())
#
#         # 可视化检测结果
#         if visualize and len(person_boxes) != 1:
#             frame_vis = frame.copy()
#             for box, class_id, score in zip(boxes, classes, scores):
#                 x1, y1, x2, y2 = map(int, box)
#                 label = f"{names[int(class_id)]} {score:.2f}"
#                 color = (0, 255, 0) if names[int(class_id)] == "person" else (0, 0, 255)
#                 # 绘制边界框
#                 cv2.rectangle(frame_vis, (x1, y1), (x2, y2), color, 2)
#                 # 绘制标签
#                 cv2.putText(frame_vis, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
#
#             if output_dir:
#                 os.makedirs(output_dir, exist_ok=True,mode=0o777)
#                 output_path = os.path.join(output_dir, f"vis_{frame_idx}.jpg")
#                 cv2.imwrite(output_path, frame_vis)
#                 logging.info(f"Visualization saved to {output_path}")
#
#     return person_boxes, len(person_boxes), score


def extract_bbox_yolo_with_ratio(frame, model, confidence_threshold=0.5, min_ratio=0.2):
    """
    使用 YOLO 模型检测人体框并按比例过滤过小的框。
    """
    frame_height, frame_width = frame.shape[:2]
    obj_data = model.predict(frame, save=False)
    person_boxes = []

    for result in obj_data:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()  # 置信度
        names = result.names  # 类别名称字典

        # 筛选出 "person" 类别的框，并根据置信度和比例过滤
        for box, class_id, score in zip(boxes, classes, scores):
            if names[int(class_id)] == "person" and score >= confidence_threshold:
                x_min, y_min, x_max, y_max = box
                width = x_max - x_min
                height = y_max - y_min

                if width / frame_width >= min_ratio and height / frame_height >= min_ratio:
                    person_boxes.append(box.tolist())

    return person_boxes


def extract_bbox(frame, wholebody, min_keypoints=4):

    keypoints, scores, bboxes = wholebody(frame)

    # 检查关键点数量
    valid_keypoints_count = sum([1 for score in scores if score > 0.5])
    if valid_keypoints_count < min_keypoints:
        return False

    return True

def extract_hand_bbox(hand_data):
    """
    从手部关键点中提取边界框。
    :param hand_data: tuple，包含手部关键点和置信度。
    :return: list，每只手的边界框 [x_min, y_min, x_max, y_max]。
    """
    keypoints, scores = hand_data
    # 这里scores需要利用到了，会检测错误
    bboxes = []
    for hand_keypoints in keypoints:
        x_coords = hand_keypoints[:, 0]  # 提取所有 x 坐标
        y_coords = hand_keypoints[:, 1]  # 提取所有 y 坐标
        x_min, y_min = np.min(x_coords), np.min(y_coords)
        x_max, y_max = np.max(x_coords), np.max(y_coords)
        bboxes.append([x_min, y_min, x_max, y_max])
    return bboxes

def get_combined_bbox(bboxes):
    """
    通过合并多个边界框，计算一个包含所有框的整体裁剪框。

    Args:
        bboxes: list of bounding boxes, 每个框为 [x1, y1, x2, y2] 格式

    Returns:
        combined_bbox: 合并后的裁剪框 [min_x, min_y, max_x, max_y]
    """
    # 初始化最小和最大坐标
    min_x, min_y = np.inf, np.inf
    max_x, max_y = -np.inf, -np.inf

    # 遍历所有框，更新最小和最大坐标
    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        min_x = min(min_x, x1)
        min_y = min(min_y, y1)
        max_x = max(max_x, x2)
        max_y = max(max_y, y2)

    return [min_x, min_y, max_x, max_y]


def judge_valid_points(bbox):
    left, top, right, bottom = bbox[0]  # human bbox


    height = bottom - top
    new_top = max(0, top - 0.2 * height)

    # kpt_thr = 0.45
    # if scores[17] >= kpt_thr:
    #     top = (top + keypoints[17][1]) / 2

    # if scores[5] >= kpt_thr and scores[6] >= kpt_thr:  # right and left shoulder
    #     new_bottom = min(bottom, max(keypoints[5][1], keypoints[6][1]))
    #     # new_left = min(left, (left + keypoints[6][0]) / 2)
    #     # new_right = min(right, (right + keypoints[5][0]) / 2)
    #     if scores[4] >= kpt_thr and scores[3] >= kpt_thr:
    #         new_left = min(keypoints[4][0], keypoints[6][0], keypoints[0][0])
    #         new_right = max(keypoints[3][0], keypoints[5][0], keypoints[0][0])
    #     else:
    #         new_left = keypoints[6][0]
    #         new_right = keypoints[5][0]

    return (left, int(new_top), right, bottom)

class YOLO11_ONNX:

    def __init__(self, model_path, confidence_thres=0.5, iou_thres=0.45):
        self.model_path = model_path
        self.conf_thres = confidence_thres
        self.iou_thres = iou_thres

        # 设置 ONNX Runtime SessionOptions
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1

        self.session = ort.InferenceSession(
            model_path,
            session_options=session_options,
            providers=['CUDAExecutionProvider','CPUExecutionProvider']
        )

        self.input_name = self.session.get_inputs()[0].name
        input_shape = self.session.get_inputs()[0].shape
        self.input_width = input_shape[2]
        self.input_height = input_shape[3]

    def letterbox(self, img):
        h0, w0 = img.shape[:2]
        r = min(self.input_width  / w0, 
                self.input_height / h0)
        # compute resized dims
        new_w, new_h = int(round(w0 * r)), int(round(h0 * r))
        img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # total padding needed
        dw = self.input_width  - new_w
        dh = self.input_height - new_h

        # split into top/bottom, left/right
        top    = int(np.floor(dh/2))
        bottom = int(np.ceil (dh/2))
        left   = int(np.floor(dw/2))
        right  = int(np.ceil (dw/2))

        img_padded = cv2.copyMakeBorder(
            img_resized,
            top, bottom, left, right,
            cv2.BORDER_CONSTANT,
            value=(114,114,114)
        )
        return img_padded, r, left, top

    # def letterbox(self, img):
    #     shape = img.shape[:2]
    #     r = min(self.input_width / shape[1], self.input_height / shape[0])
    #     new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    #     dw, dh = (self.input_width - new_unpad[0]) / 2, (self.input_height - new_unpad[1]) / 2

    #     img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    #     img_padded = cv2.copyMakeBorder(img_resized, int(dh), int(dh), int(dw), int(dw),
    #                                     cv2.BORDER_CONSTANT, value=(114, 114, 114))
    #     return img_padded, r, dw, dh

    def predict(self, frame):
        img_padded, r, dw, dh = self.letterbox(frame)
        img_input = img_padded[:, :, ::-1] / 255.0
        img_input = np.transpose(img_input, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        # print(img_input.shape,"img_inputimg_inputimg_input")
        outputs = self.session.run(None, {self.input_name: img_input})
        outputs = np.transpose(np.squeeze(outputs[0]))

        result, boxes, scores, class_ids = [], [], [], []
        for output in outputs:
            score = max(output[4:])
            if score >= self.conf_thres:
                class_id = np.argmax(output[4:])
                class_name = CLASS_NAMES.get(class_id, "unknown")
                x, y, w, h = output[:4]

                x = (x - dw) / r
                y = (y - dh) / r
                w = w / r
                h = h / r

                left = max(0, min(int(x - w / 2), frame.shape[1]))
                top = max(0, min(int(y - h / 2), frame.shape[0]))
                right = min(int(x + w / 2), frame.shape[1])
                bottom = min(int(y + h / 2), frame.shape[0])

                boxes.append([left, top, right, bottom])
                scores.append(score)
                class_ids.append(class_id)

                result.append({
                    "bbox": [left, top, right, bottom],
                    "class_name": class_name,
                    "score": round(score, 3)
                })

        indices = cv2.dnn.NMSBoxes(boxes, scores, self.conf_thres, self.iou_thres)
        if isinstance(indices, tuple) or len(indices) == 0:
            final_result = []
        else:
            indices = indices.flatten()
            final_result = [result[i] for i in indices]
        return final_result

def extract_bbox_yolo_1(frame, model_yolo, frame_idx, visualize=True, output_dir=None):
    """
    使用 YOLO ONNX 模型检测多物体，不进行 NMS 去重。
    """
    # 运行模型进行预测
    # batch_frames = np.stack([frame, frame], axis=0)
    result = model_yolo.predict(frame)
    # 可视化结果
    if visualize and result:
        frame_vis = frame.copy()
        for obj in result:
            x1, y1, x2, y2 = obj['bbox']
            label = f"{obj['class_name']} {obj['score']:.2f}"
            color = (0, 255, 0) if obj['class_name'] == "person" else (0, 0, 255)
            cv2.rectangle(frame_vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame_vis, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 保存可视化结果
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"vis_{frame_idx}.jpg")
            cv2.imwrite(output_path, frame_vis)

    return result


def detect_person_mmdet(frame_bgr, inference_detector, model, score_thr=0.5):
    result = inference_detector(model, frame_bgr)
    # person_detections = result[0]
    pred_instances = result.pred_instances
    if pred_instances is None:
        return []
    bboxes_tensor = pred_instances.bboxes    # shape (N, 4)
    scores_tensor = pred_instances.scores    # shape (N,)
    labels_tensor = pred_instances.labels    # shape (N,)

    bboxes = bboxes_tensor.cpu().numpy() 
    scores = scores_tensor.cpu().numpy() 
    labels = labels_tensor.cpu().numpy() 

    # 5. 只保留 label == 0（person）且 score >= score_thr 的 bbox
    person_boxes = []
    for bbox, score, label in zip(bboxes, scores, labels):
        if int(label) == 0 and float(score) >= score_thr:
            x1, y1, x2, y2 = bbox
            # cv2.imwrite(f"/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/video/mdmet/test_{score}.jpg", frame_bgr[int(y1):int(y2), int(x1):int(x2)])
            person_boxes.append([int(x1), int(y1), int(x2), int(y2)])

    return person_boxes


