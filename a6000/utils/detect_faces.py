import cv2
import face_alignment
import numpy as np
import torch

fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, dtype=torch.float16,
                                  device='cuda', face_detector='sfd',
                                  face_detector_kwargs={'path_to_detector': 's3fd-619a316812.pth'})

def create_bounding_box(landmarks):
    x_y_min = landmarks.min(axis=0)
    x_y_max = landmarks.max(axis=0)
    return np.concatenate([x_y_min, x_y_max], axis=0)

def filter_small_faces_relative(frame, bboxes, frame_width, frame_height, min_face_ratio=0.1):
    filtered_bboxes = []
    for bbox in bboxes:
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        face_area = width * height
        frame_area = frame_width * frame_height
        if face_area / frame_area >= min_face_ratio:
            filtered_bboxes.append(bbox)
    return filtered_bboxes

def is_occluded(landmarks):
    important_landmarks = [36, 39, 42, 45, 30, 48, 54]  # 左右眼、鼻尖、左右嘴角的关键点索引
    for idx in important_landmarks:
        if landmarks[idx].sum() == 0:
            return True
    return False

# 区域的模糊检测
def is_blurry_region(frame, bbox, threshold=20.0):
    x1, y1, x2, y2 = map(int, bbox)
    face_region = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
    variance_of_laplacian = cv2.Laplacian(gray, cv2.CV_64F).var()
    # print(variance_of_laplacian, "variance_of_laplacian")
    return variance_of_laplacian < threshold

'''
输入frame
输出人脸数量+遮挡检测框（点）
'''
def detect_faces(frame,mini_ratio):
    frame_height, frame_width = frame.shape[:2]
    landmarks = fa.get_landmarks_from_image(frame)
    if landmarks is None:
        return 0, []  # 返回人脸数量为 0 和空遮挡框列表
    bboxes = [create_bounding_box(landmark) for landmark in landmarks]
    # 过滤掉太小的人脸,计算人脸的数量
    filtered_bboxes = filter_small_faces_relative(frame, bboxes, frame_width, frame_height,min_face_ratio=mini_ratio)
    if len(filtered_bboxes) >= 2:
        return 2, [] # 返回人脸数和空列表
    else:
        occluded_faces = []
        # blurry_faces = []
        for bbox, landmark in zip(filtered_bboxes, landmarks):
            if is_occluded(landmark):
                occluded_faces.append(bbox) # 记录面部遮挡的情况
        return 1, occluded_faces