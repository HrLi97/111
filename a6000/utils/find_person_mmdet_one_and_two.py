from retinaface import RetinaFace
from utils.detect_body import *

def find_person_mmdet_one_and_two(frame, inference_detector, mmdet_model, frame_idx, score_thr=0.7):

    result = []
    flag = True

    person_boxes = detect_person_mmdet(frame, inference_detector, mmdet_model, score_thr=0.7)
    if len(person_boxes) == 1:
            x1, y1, x2, y2 = person_boxes[0]
            ref_crop = frame[y1:y2, x1:x2]
            # 保存参考图（可选）
            ref_path = os.path.join("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0612_out/mmdet", f"ref_person_{frame_idx}.jpg")
            cv2.imwrite(ref_path, ref_crop)
            result.append(ref_crop)

    elif len(person_boxes) == 2 :
        # 如果是两个人，对每个人进行截图，判断存不存在两个人脸，有的话就是不合格
        for person_idx, person_box in enumerate(person_boxes) :
            x1, y1, x2, y2 = person_box
            ref_crop = frame[y1:y2, x1:x2]
            ref_path = os.path.join("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/test/0612_out/mmdet", f"ref_person_{frame_idx}_{person_idx}.jpg")
            cv2.imwrite(ref_path, ref_crop)
            face = RetinaFace.detect_faces(ref_crop)
            print(face,"facefacefacefacefacefacefaceface")
            if face:
                 len_face = len(face)
                 if len_face == 1:
                      result.append(ref_crop)

    elif len(person_boxes) > 2:
         flag = False

    return result, flag