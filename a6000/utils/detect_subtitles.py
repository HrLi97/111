import os
import cv2
import numpy as np
import easyocr

reader = easyocr.Reader(['ch_sim','en'],gpu=True)
KEY_WORK = ["加","粉","丝","团"]

# TODO 这里需要放宽对KEY_WORK的判断
def is_subtitle_box(dt_boxes, frame_height,st_ratio=0):
    keywords = KEY_WORK
    sad = 0
    if dt_boxes is None:
        return []
    subtitle_boxes = []
    for box, text, conf in dt_boxes:
        subtitle_boxes.append(box)
        if keywords and any(kw in text for kw in keywords):
            sad = 1
    return subtitle_boxes,sad

def detect_subtitles(frame,frame_height,st_ratio):
    result = reader.readtext(frame)
    subtitle_boxes, sad = is_subtitle_box(result, frame_height,0)
    return subtitle_boxes, sad

def get_ST_combined_bbox(bboxes):
    """
    合并所有边界框，计算最大包围框。
    :param bboxes: 多个边界框，格式为 [[(x1, y1), (x2, y2), ...], ...]
    :return: 最大包围框 (x_min, y_min, x_max, y_max)
    """
    if not bboxes:
        return None

    x_min, y_min, x_max, y_max = float('inf'), float('inf'), float('-inf'), float('-inf')

    for box in bboxes:
        # 如果是多边形，提取其 x 和 y 的最小/最大值
        x_coords = [point[0] for point in box]
        y_coords = [point[1] for point in box]
        x_min = min(x_min, min(x_coords))
        y_min = min(y_min, min(y_coords))
        x_max = max(x_max, max(x_coords))
        y_max = max(y_max, max(y_coords))

    return [x_min, y_min, x_max, y_max]

def visualize_subtitle_boxes(frame, subtitle_boxes):
    """
    可视化字幕框。
    :param frame: 视频帧
    :param subtitle_boxes: 字幕框列表
    """
    save_dir = "test/scenes_face_subtitles_detection/talking/youtube/subtitle_issues/111"
    num = 0
    print(subtitle_boxes,"subtitle_boxes:")
    for box in subtitle_boxes:
        pts = [(int(pt[0]), int(pt[1])) for pt in box]
        cv2.polylines(frame, [np.array(pts)], isClosed=True, color=(0, 255, 0), thickness=2)

        # 构造保存路径
        os.makedirs(save_dir, exist_ok=True,mode=0o777)
        save_path = os.path.join(save_dir, f"{111}_frame_{frame[0][0]}_{frame[0][1]}.jpg")
        num+=1

        # 保存到本地
        cv2.imwrite(save_path, frame)
