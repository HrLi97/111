# -- coding: utf-8 --
import json
import logging
import math
import os
import re
import subprocess
import time
import cv2
import ray
import sys
from scipy import signal
import torch
import numpy as np
import supervision as sv
from torchvision.ops import box_convert
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import csv
import librosa
import shutil
from accelerate import PartialState
import ffmpeg
import soundfile as sf
from decord import VideoReader, cpu
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
sys.path.insert(0, "/home/ubuntu/Grounded-SAM-2")
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/")
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking")
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmpose-main")
# sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/utils")
sys.path.insert(0, "/home/ubuntu/Grounded-SAM-2/grounding_dino")
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Music-Source-Separation-Training")
sys.path.append("/home/ubuntu/MyFiles/haoran/code/music_seperatio/clearvoice")
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/syncnet_python-master")
# from models.common import DetectMultiBackend 
from Data_process_talking.utils.detect_body import *
from yolov91.yolov9.models.common import DetectMultiBackend
from yolov91.yolov9.utils1.plots import Annotator, colors, save_one_box
from yolov91.yolov9.utils1.torch_utils import select_device, smart_inference_mode
from yolov91.yolov9.utils1.general import (LOGGER, Profile, check_file, check_img_size, check_imshow, check_requirements, colorstr, cv2,
                           increment_path, non_max_suppression, print_args, scale_boxes, strip_optimizer, xyxy2xywh)
from process_for_tvshow.pipeline.utils import *
from ProcessVideo_ray import *
from scipy.io import wavfile
from SyncNetInstance import *
from detectors import S3FD
from clearvoice.clearvoice import ClearVoice
import easyocr
from utils_separation import demix, get_model_from_config
from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor 
from groundingdino.util.inference import load_model, load_image, predict
import groundingdino.datasets.transforms as T
import torchvision.transforms as T1
# from utils.detect_body import *
GROUNDING_DINO_CONFIG = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/Grounded-SAM-2-main/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
GROUNDING_DINO_CHECKPOINT = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/Grounded-SAM-2-main/gdino_checkpoints/groundingdino_swint_ogc.pth"
BOX_THRESHOLD_HAND = 0.35
BOX_THRESHOLD = 0.45
TEXT_THRESHOLD = 0.4
PERSON_CONFIDENCE = 0.5
import pycocotools.mask as mask_util
import pandas as pd
from rtmlib import Wholebody, draw_skeleton, PoseTracker
import argparse
from typing import Tuple
from pyannote.audio import Pipeline

local_files_only=True 
# from old_pipeline.speaker_recognition_0_ray import *
try:
    from mmdet.apis import inference_detector, init_detector
    has_mmdet = True
except (ImportError, ModuleNotFoundError):
    has_mmdet = False

def load_model_mm(checkpoint, use_torchscript=False):
    if use_torchscript:
        return torch.jit.load(checkpoint)
    else:
        return torch.export.load(checkpoint).module()

def merge_time_speaker_intervals(time_speaker, tolerance=3.0):
    if not time_speaker:
        return []

    time_speaker.sort(key=lambda x: x[0])
    merged = [time_speaker[0]]

    for current in time_speaker[1:]:
        last = merged[-1]
        if current[0] - last[1] <= tolerance and current[2] == last[2]:
            merged[-1] = [last[0], max(last[1], current[1]), last[2]]
        else:
            merged.append(current)
    return merged

if torch.cuda.get_device_properties(0).major >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def load_image(image_rgb) -> Tuple[np.array, torch.Tensor]:
    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    image_source = Image.fromarray(image_rgb)
    image_transformed, _ = transform(image_source, None)
    return image_transformed


# def load_model_pose():

#     device = 'cuda'
#     backend = 'onnxruntime'  # opencv, onnxruntime
#     openpose_skeleton = True
    
#     wholebody = Wholebody(
#         to_openpose=openpose_skeleton,
#         mode="performance",
#         backend=backend,
#         device=device
#     )
    
#     return wholebody

def load_model_pose(face_only: bool = True):
    device  = 'cuda'
    backend = 'onnxruntime'
    wholebody = Wholebody(
        to_openpose=True,
        mode="performance",
        backend=backend,
        device=device
    )

    # face 在 wholebody 输出里，从索引 25 开始，连续 70 点（取前 68）
    face_start = 25
    face_n     = 68

    if face_only:
        def pose_face(img):
            # 调用原模型
            kpts_out, scores_out = wholebody(img)
            kpts = kpts_out[0] if isinstance(kpts_out, (list, tuple)) else kpts_out
            scores = scores_out[0] if isinstance(scores_out, (list, tuple)) else scores_out

            # 如果是单人 (K,3)，转成 (1,K,3)
            if kpts.ndim == 2:
                kpts = kpts[None, ...]
            # 如果是单人 scores (K,), 转成 (1,K)
            if scores.ndim == 1:
                scores = scores[None, ...]

            # 只保留第一个人的 68 点 (x,y)
            # kpts shape 现在一定是 (N, total_K, 3)
            kp68 = kpts[0, face_start:face_start+face_n, :2]   # (68,2)
            sc68 = scores[0, face_start:face_start+face_n]    # (68,)

            return kp68, sc68

        return pose_face

    else:
        # 返回全身 + 脸 + 手 + 脚
        return wholebody


def read_video_with_decord(video_path, use_gpu=False):
    try:
        device = cpu(0)
        vr = VideoReader(video_path, ctx=device)
        first_frame = vr[0]
        if hasattr(first_frame, "asnumpy"):
            height, width = first_frame.asnumpy().shape[:2]
        elif hasattr(first_frame, "numpy"):
            height, width = first_frame.numpy().shape[:2]
        else:
            raise TypeError(f"Unsupported frame data type: {type(first_frame)}")
        total_frame = len(vr)
        return vr, total_frame, height, width

    except RuntimeError as e:
        raise RuntimeError(f"Error reading video file: {video_path}\n{str(e)}")

def calculate_IOU(box1, box2):
    
    if isinstance(box1[0], list): 
        x_coords = [point[0] for point in box1]
        y_coords = [point[1] for point in box1]
        box1 = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

    if isinstance(box2, str):
        box2 = json.loads(box2)

    box1 = np.array(box1).flatten()
    box2 = np.array(box2).flatten()

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0

def run_one(path, model, opt, config, device, verbose=False):
    instruments = config.training.instruments.copy()
    if config.training.target_instrument is not None:
        instruments = [config.training.target_instrument]

    mix, sr = librosa.load(path, sr=44100, mono=False)
    if len(mix.shape) == 1:
        mix = np.stack([mix, mix], axis=0)

    mix_orig = mix.copy()
    if config.inference.get('normalize', False):
        mono = mix.mean(0)
        mean = mono.mean()
        std = mono.std()
        mix = (mix - mean) / std

    track_proc_list = [mix.copy()]
    if opt.use_tta:
        track_proc_list.extend([mix[::-1].copy(), -1. * mix.copy()])

    full_result = []
    for mix in track_proc_list:
        waveforms = demix(config, model, mix, device, pbar=not opt.disable_detailed_pbar, model_type="mel_band_roformer")
        full_result.append(waveforms)

    waveforms = full_result[0]
    for i in range(1, len(full_result)):
        d = full_result[i]
        for el in d:
            if i == 2:
                waveforms[el] += -1.0 * d[el]
            elif i == 1:
                waveforms[el] += d[el][::-1].copy()
            else:
                waveforms[el] += d[el]
    for el in waveforms:
        waveforms[el] /= len(full_result)

    # if opt.extract_instrumental:
    #     instr = 'vocals' if 'vocals' in instruments else instruments[0]
    #     instruments.append('instrumental')
    #     waveforms['instrumental'] = mix_orig - waveforms[instr]

    save_data = {
        'waveforms': waveforms,
        'sr': sr,
        'mix_orig': mix_orig,
        'instruments': instruments,
        'vid_path': path,
        'normalize_params': (mean, std) if config.inference.get('normalize', False) else None
    }
    return save_data

def inference_faces(DET, frames):
    dets = []
    for fidx, frame in enumerate(frames):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        bboxes = DET.detect_faces(frame_rgb, conf_th=0.5, scales=[0.2])
        dets.append([{
            'frame': fidx,
            'bbox': bbox[:-1].tolist(),
            'conf': bbox[-1]
        } for bbox in bboxes])
    return dets

def SE(path, myClearVoice):
    file_name = path.replace('_vocals', '_SE48K')
    output_wav = myClearVoice(input_path=path, online_write=False)
    myClearVoice.write(output_wav, output_path=file_name)
    return output_wav, file_name

def process_audio_files(wav_paths, pipeline):

    time_speaker = []
    wav_path = wav_paths

    print(wav_paths,"wav_pathswav_paths")

    try:
        annotations = pipeline(wav_path)
        for turn, _, speaker in annotations.itertracks(yield_label=True):
            speaker_idx = int(speaker[-1])
            curr_ = [float(f"{turn.start:.1f}"), float(f"{turn.end:.1f}"), speaker_idx]
            time_speaker.append(curr_)
    except Exception as e:
        logging.error(f"Error processing {wav_path}: {e}")
        time_speaker = []

    # 融合间隔较短的最长说话人数据
    # time_speaker = merge_time_speaker_intervals(time_speaker, tolerance=0.5)

    # 丢弃时长不足0.3s的片段
    time_speaker = [seg for seg in time_speaker if seg[1] - seg[0] >= 0.2]

    return{
        "time_speaker":time_speaker,
    }


def process_item_person_2(model_yolo, vid_path, vr, saved_vid_root, grounding_model, image_predictor, video_predictor, tag, BOX_THRESHOLD_1):
    # 初始化视频预测状态
    inference_state = video_predictor.init_state(video_path=vid_path)
    TEXT_PROMPT = f"{tag}."
    bbox_dict = {}      
    video_segments = {}
    mask_dict = {}
    OBJECTS = []   
    fps = vr.get_avg_fps()
    out_width, out_height = vr[0].shape[1], vr[0].shape[0]
    person_num = 0
    # seeds用于存储每一个tag的信息 start frame等
    seeds = []
    # 用于收集，已经收集到seed的label 不要重复来了
    collected_labels = set()

    # 找到最多的人
    for frame_idx in range(0, len(vr),5):
        frame_np = vr[frame_idx].numpy()
        if tag.lower() == "face":
            boxes, confs, labels, _ = predict(
                model=grounding_model,
                image=load_image(frame_np),
                caption=TEXT_PROMPT,
                box_threshold=BOX_THRESHOLD_1,
                text_threshold=TEXT_THRESHOLD,
            )
            person_num = max(person_num, len(boxes))
        else:
            dets = extract_bbox_yolo_1(frame_np, model_yolo, frame_idx, False, "12.17")
            person_num = sum(1 for d in dets if d["class_name"] == tag)

    if person_num > 3 or person_num < 1:
        return bbox_dict, mask_dict, video_segments, OBJECTS

    # 分别找到每个人出现的基本信息
    for frame_idx in range(0, len(vr)):
        image_source = vr[frame_idx].numpy()
        image = load_image(image_source) 
        
        all = predict(
            model=grounding_model,
            image=image,
            caption=TEXT_PROMPT,
            box_threshold=BOX_THRESHOLD_1,
            text_threshold=TEXT_THRESHOLD,
        )
        print(all,"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
        # 这里需要利用ratain-face来对人脸进行区分
        if len(boxes) == 0:
            continue
        # 从 0~1 归一化 coords 转为像素级 xyxy
        h, w, _ = frame_np.shape
        boxes = boxes * torch.Tensor([w, h, w, h])
        input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        # 收集信息到seeds中，保证收集到足够的信息然后退出
        if len(seeds) != len(boxes):
            i = len(seeds)
            seeds.append((frame_idx, input_boxes[i], labels[i]))

        # for box, label in zip(input_boxes, labels):
        #     if (len(seeds) < person_num) and (label not in collected_labels):
        #         seeds.append((frame_idx, box, label))
        #         collected_labels.add(label)
        #     else:
        #         break

        if len(seeds) >= person_num:
            break
    
    print(seeds,"seedsseedsseedsseedsseedsseedsvv")
        
    # 利用基本的信息对每个人进行跟踪
    OBJECTS = [label for _, _, label in seeds]
    for obj_id, (seed_frame, seed_box, _) in enumerate(seeds, start=1):
        video_predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=seed_frame,
            obj_id=obj_id,
            box=seed_box,
        )

    # —— 统一一次 propagate 到全视频 —— 
    for out_frame_idx, out_obj_ids, out_mask_logits in video_predictor.propagate_in_video(inference_state):
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
    }

    for frame_idx, segments in video_segments.items():
        object_ids = list(segments.keys())
        masks = list(segments.values())
        masks = np.concatenate(masks, axis=0)
        detections = sv.Detections(
            xyxy=sv.mask_to_xyxy(masks),
            mask=masks,
            class_id=np.array(object_ids, dtype=np.int32),
        )

        if frame_idx not in bbox_dict:
            bbox_dict[frame_idx] = {}

        # 第一部分：使用 video_segments 中的 object_ids 初始化 bbox
        for i, obj_id in enumerate(object_ids):
            bbox = detections.xyxy[i]
            if obj_id not in bbox_dict[frame_idx]:
                bbox_dict[frame_idx][obj_id] = [] 
            bbox_dict[frame_idx][obj_id].append(bbox.tolist())
        
        # 第二部分：确保对于内层循环中的每个 object_id，都已经初始化对应的键
        for object_id, (label, box) in enumerate(zip(OBJECTS, input_boxes), start=1):
            if object_id not in bbox_dict[frame_idx]:
                bbox_dict[frame_idx][object_id] = []  # 如果不存在则初始化
            bbox_dict[frame_idx][object_id].append(box.tolist())

        for i, obj_id in enumerate(object_ids):
            mask = detections.mask[i]
            rle = mask_util.encode(np.asfortranarray(mask))
            rle['counts'] = rle['counts'].decode('utf-8')
            # mask_dict.setdefault(obj_id, []).append(rle)
            mask_dict.setdefault(obj_id, {})[frame_idx] = rle
    
    return bbox_dict, mask_dict, video_segments, OBJECTS


def visualize(vid_path,video_segments,fps,out_width,out_height,save_vis_file_path,vr,OBJECTS):

    writer_vis = (ffmpeg
            .input('pipe:', format='rawvideo', pix_fmt='rgb24',
                    s='{}x{}'.format(out_width, out_height), r=fps)
            .output(save_vis_file_path, vcodec='libx264', pix_fmt='yuv444p',
                    video_bitrate="10M", r=fps)
            .overwrite_output()
            .run_async(pipe_stdin=True))
    ID_TO_OBJECTS = {i: obj for i, obj in enumerate(OBJECTS, start=1)}

    for frame_idx, segments in video_segments.items():
        object_ids = list(segments.keys())
        masks = list(segments.values())
        masks = np.concatenate(masks, axis=0)  # Todo
        detections = sv.Detections(
            xyxy=sv.mask_to_xyxy(masks),  # (n, 4)
            mask=masks, # (n, h, w)
            class_id=np.array(object_ids, dtype=np.int32),
        )

        box_annotator = sv.BoxAnnotator()
        annotated_frame = box_annotator.annotate(scene=vr[frame_idx].numpy().copy(), detections=detections)
        label_annotator = sv.LabelAnnotator()
        annotated_frame = label_annotator.annotate(annotated_frame, detections=detections, labels=[ID_TO_OBJECTS[i] for i in object_ids])
        mask_annotator = sv.MaskAnnotator()
        annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=detections)
        writer_vis.stdin.write(np.ascontiguousarray(annotated_frame).tobytes())
    writer_vis.stdin.close()
    writer_vis.wait()


# # 没有音频轨道,视频流应该是h264
# from moviepy import VideoFileClip, AudioFileClip
# def visualize_tracks_with_audio(video_reader,
#                                 person_bbox_dict,
#                                 all_speaker_data,
#                                 output_path,
#                                 fps,
#                                 source_video_path,kp_radius=3, kp_color=(0,0,255)):
#     spf = {}
#     for rec in all_speaker_data:
#         sid = rec['speaker_id']
#         for f, rle in rec['mask'].items():
#             poses = rec['poses'].get(f, {})
#             spf.setdefault(f, []).append((sid, rle, poses))

#     frame0 = video_reader[0].numpy()
#     h, w, _ = frame0.shape
#     # 'avc1' is the fourcc for H.264 in many builds of OpenCV
#     fourcc = cv2.VideoWriter_fourcc(*'avc1')
#     writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

#     for idx in range(len(video_reader)):
#         frame = video_reader[idx].numpy()
#         vis   = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

#         # draw each speaker's mask + keypoints
#         for sid, rle, poses in spf.get(idx, []):
#             m = mask_util.decode(rle)
#             if m.ndim == 3 and m.shape[2] == 1:
#                 m = m[:,:,0]
#             mask_bin = m.astype(np.uint8)
#             mask_vis = (mask_bin * 255).astype(np.uint8)
#             colored  = np.zeros_like(vis)
#             colored[:,:,1] = mask_vis
#             vis = cv2.addWeighted(vis, 1.0, colored, 0.5, 0)

#             for xg, yg in poses.get('keypoints', []):
#                 cv2.circle(vis, (int(xg), int(yg)), kp_radius, kp_color, -1)
#             if poses.get('keypoints'):
#                 x0, y0 = map(int, poses['keypoints'][0])
#                 cv2.putText(vis, f"S:{sid}", (x0, max(y0-10,10)),
#                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

#         writer.write(vis)

#     writer.release()

#     video_clip = VideoFileClip(output_path)
#     audio_clip = AudioFileClip(source_video_path)
#     final_clip = video_clip.set_audio(audio_clip)

#     final_path = output_path.replace('.mp4', '_final.mp4')
#     final_clip.write_videofile(
#         final_path,
#         codec='libx264',       # H.264
#         audio_codec='aac',     # AAC for audio
#         temp_audiofile='tmp-audio.m4a',
#         remove_temp=True
#     )
#     return final_path

import subprocess
import shlex
def visualize_tracks(video_reader,
                     person_bbox_dict,
                     all_speaker_data,
                     output_path,
                     fps,
                     kp_radius=3,
                     kp_color=(0,0,255)):
    if isinstance(all_speaker_data, dict):
        recs = []
        for pid, data in all_speaker_data.items():
            recs.append({
                'speaker_id':pid,
                'mask':data.get('masks', {}),
                'poses':data.get('poses', {})
            })
    else:
        recs = all_speaker_data


    spf = {}
    for rec in recs:
        sid = rec['speaker_id']
        for f, rle in rec['mask'].items():
            poses = rec['poses'].get(f, {})
            spf.setdefault(f, []).append((sid, rle, poses))

    frame0 = video_reader[0].numpy()
    h, w, _ = frame0.shape
    cmd = (
        f'ffmpeg -y '
        f'-f rawvideo -pixel_format bgr24 -video_size {w}x{h} -framerate {fps} -i - '
        f'-c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p '
        f'{output_path}'
    )
    proc = subprocess.Popen(shlex.split(cmd), stdin=subprocess.PIPE)

    for idx in range(len(video_reader)):
        frame = video_reader[idx].numpy()
        vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        for sid, rle, poses in spf.get(idx, []):
            mask_arr = mask_util.decode(rle)
            if mask_arr.ndim == 3 and mask_arr.shape[2] == 1:
                mask_arr = mask_arr[:, :, 0]
            mask_bin = (mask_arr.astype(np.uint8) * 128)
            colored = np.zeros_like(vis)
            colored[:, :, 1] = mask_bin
            vis = cv2.addWeighted(vis, 1.0, colored, 0.3, 0)

            kpts = poses.get('keypoints', [])
            for xg, yg in kpts:
                cv2.circle(vis, (int(xg), int(yg)), kp_radius, kp_color, -1)
            if kpts:
                x0, y0 = map(int, kpts[0])
                cv2.putText(vis, f"S:{sid}", (x0, max(y0-10, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        proc.stdin.write(vis.tobytes())

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg failed with code {proc.returncode}")


def calculate_mouth_movement(keypoints, prev_mouth_position=None):
    if keypoints is None or len(keypoints) == 0:
        return None,None,None
    
    mouth_keypoints = keypoints[85:96]
    print(len(keypoints),"keypointskeypointskeypoints")
    print(len(mouth_keypoints),"len(mouth_keypoints)len(mouth_keypoints)")
    
    if len(mouth_keypoints) < 10:
        return None,None,None

    # 计算上下嘴唇的距离，通常我们可以选择下唇的两个关键点（下唇中间的两个点）和上唇的两个关键点（上唇中间的两个点）
    # 假设使用下唇（87, 88）和上唇（94, 95）的两个点计算
    upper_lip = (mouth_keypoints[2] + mouth_keypoints[3]) / 2  # 上唇的平均点
    lower_lip = (mouth_keypoints[9] + mouth_keypoints[10]) / 2  # 下唇的平均点

    # 计算嘴巴的开合度
    mouth_opening = np.linalg.norm(upper_lip - lower_lip)

    # 计算嘴巴的运动
    mouth_movement = 0
    if prev_mouth_position is not None:
        mouth_movement = np.linalg.norm(mouth_keypoints.mean(axis=0) - prev_mouth_position)

    return mouth_opening, mouth_movement, mouth_keypoints.mean(axis=0)


def track_for_landmarks(tracks,vr,):
    pass

def get_time_speaker(file_name, pipeline, use_segmentation=False):
        audio_data, sr = librosa.load(file_name, sr=16000)
        if use_segmentation:
            segments = process_audio_files(file_name, pipeline)
            time_speaker = [
                [start / sr, end / sr, 0]
                for start, end in segments
            ]
        else:
            duration = len(audio_data) / sr
            time_speaker = [[0.0, duration, 0]]
        
        return {'time_speaker': time_speaker}


class Worker:
    def __init__(self):

        '''
        大体流程：
        1. 先增强，再过滤，再判断
        1. 使用声源分离和增强,拿纯人声的wav和视频结合
        利用process_audio_files来判断有几个声音，判断
        3. 增强 判断有几个声音 遍历生源，遍历

        TODO 超过三个人的片段就直接丢弃了

        2. 使用gounded-sam2检测嘴部mask,得到一个个小视频,使用syncnet分别计算得到参数,置信度过低计算帧之间mask的面积变化
        3. 保存结果,即筛选音画不同步,多人的场景可以,但是只能一个人说话,需要说话人的mask
        '''

        import sys
        sys.path.insert(0, "/home/ubuntu/Grounded-SAM-2")
        sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/")
        sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking")
        sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmpose-main")
        # sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/utils")
        sys.path.insert(0, "/home/ubuntu/Grounded-SAM-2/grounding_dino")
        sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Music-Source-Separation-Training")
        sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/syncnet_python-master")

        self.grounding_model = load_model(
            model_config_path=GROUNDING_DINO_CONFIG, 
            model_checkpoint_path=GROUNDING_DINO_CHECKPOINT,
            device="cuda"
        )
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        sam2_checkpoint = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/samurai/sam2/checkpoints/sam2.1_hiera_large.pt"

        self.model_yolo = YOLO11_ONNX("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/ultralytics/yolo11n.onnx")
        
        self.video_predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint)
        sam2_image_model = build_sam2(model_cfg, sam2_checkpoint)
        self.image_predictor = SAM2ImagePredictor(sam2_image_model)

        model_type = 'mel_band_roformer'
        config_path = '/home/ubuntu/MyFiles/haoran/code/Music-Source-Separation-Training/ckpts/config_vocals_mel_band_roformer_kj.yaml'
        start_check_point = '/home/ubuntu/MyFiles/haoran/code/Music-Source-Separation-Training/ckpts/MelBandRoformer.ckpt'
        device = "cuda"

        model, config = get_model_from_config(model_type, config_path)
        state_dict = torch.load(start_check_point, map_location=device)
        model.load_state_dict(state_dict)
        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        self.myClearVoice = ClearVoice(task='speech_enhancement', model_names=['MossFormer2_SE_48K'])

        self.syncnet = SyncNetInstance()
        self.syncnet.loadParameters(opt.initial_syncnet)
        self.detector = S3FD("cuda")

        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=os.getenv("HF_TOKEN"),
        )
        self.pipeline.to(torch.device("cuda"))

        self.pose_model = load_model_pose()


    def save_and_enhance_results(self, data, output_dir):
        path = data['vid_path']
        parent_folder = os.path.basename(os.path.dirname(path))
        file_name = os.path.splitext(os.path.basename(path))[0]
        save_folder = os.path.join(output_dir, parent_folder)
        os.makedirs(save_folder, exist_ok=True)

        final_files = []
        for instr in data['instruments']:
            estimates = data['waveforms'][instr].T
            if data['normalize_params']:
                mean, std = data['normalize_params']
                estimates = estimates * std + mean

            output_file = os.path.join(save_folder, f"{file_name}_{instr}.wav")
            subtype = 'FLOAT'
            sf.write(output_file, estimates, data['sr'], subtype=subtype)
            print(f"Saved {instr} file: {output_file}")

            if instr == 'vocals':
                enhanced_file = output_file.replace('_vocals', '_SE48K')
                # 调用 ClearVoice 进行增强
                output_wav = self.myClearVoice(input_path=output_file, online_write=False)
                self.myClearVoice.write(output_wav, output_path=enhanced_file)
                print(f"Enhanced vocals saved: {enhanced_file}")
                final_files.append(enhanced_file)
            else:
                final_files.append(output_file)
        
        return final_files

    def save_results(self, data, output_dir):
        path = data['vid_path']
        parent_folder = os.path.basename(os.path.dirname(path))
        file_name = os.path.splitext(os.path.basename(path))[0]
        save_folder = os.path.join(output_dir, parent_folder)
        os.makedirs(save_folder, exist_ok=True)

        results = []
        for instr in data['instruments']:
            estimates = data['waveforms'][instr].T
            if data['normalize_params']:
                mean, std = data['normalize_params']
                estimates = estimates * std + mean
            # RGZC-17_104-108_SE48K
            output_file = os.path.join(save_folder, f"{file_name}_SE48K.wav")
            subtype = 'FLOAT'

            sf.write(output_file, estimates, data['sr'], subtype=subtype)
            results.append(output_file)

        return results

    def first_step(self, vid_path):
        separation_data = run_one(vid_path, self.model, opt, self.config, self.device)
        # final_files = self.save_and_enhance_results(separation_data, opt.store_dir)
        saved_files = self.save_results(separation_data, opt.store_dir)
        print(saved_files,"saved_filessaved_filessaved_files")
        for sep_file in saved_files:
            output_wav, file_name = SE(sep_file, self.myClearVoice)
        return output_wav, file_name

    def detect_mouth_keypoint(self, vidtracks,ii):
        from mmpose.apis import inference_topdown
        from mmpose.apis import init_model as init_pose_estimator
        from mmpose.evaluation.functional import nms
        from mmpose.registry import VISUALIZERS
        from mmpose.structures import merge_data_samples, split_instances
        from mmpose.utils import adapt_mmdet_pipeline

        detector = init_detector(opt.det_config, opt.det_checkpoint, device="cuda:0")
        detector.cfg = adapt_mmdet_pipeline(detector.cfg)

        pose_config = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmpose-main/configs/face_2d_keypoint/rtmpose/face6/rtmpose-m_8xb256-120e_face6-256x256.py"
        pose_checkpoint = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmpose-main/configs/face_2d_keypoint/rtmpose-m_simcc-face6_pt-in1k_120e-256x256-72a37400_20230529.pth"

        pose_estimator = init_pose_estimator(
            pose_config,
            pose_checkpoint,
            device="cuda:0",
            cfg_options=dict(
                model=dict(test_cfg=dict(output_heatmaps=False))))
        
        print(len(vidtracks),"vidtracksvidtrackslennnnnnnnnnnn")
        prev_mouth_position = None
        total_mouth_movement = 0
        valid_frames = 0

        movement_time_window = 10
        movement_threshold = 0

        mouth_movements = []
        for frame_idx, frame in enumerate(vidtracks):
            pred_instances = process_one_image(opt, frame, detector,pose_estimator)
            keypoints = pred_instances["keypoints"]

            frame_vis = draw_keypoints(frame.copy(), keypoints, pred_instances["keypoint_scores"], kp_thr=0.5)
            mmcv.imwrite(frame_vis, f'/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/img/111_frame_{frame_idx}_{ii}_valid.png')

            mouth_opening, mouth_movement, current_mouth_position = calculate_mouth_movement(keypoints, prev_mouth_position)
            if mouth_opening == None:
                return None
            prev_mouth_position = current_mouth_position

            mouth_movements.append({
                'frame_idx': frame_idx,
                'mouth_opening': mouth_opening,
                'mouth_movement': mouth_movement
            })

            total_mouth_movement += mouth_movement
            valid_frames += 1

            print(f"Frame {frame_idx}: Mouth Opening: {mouth_opening}, Mouth Movement: {mouth_movement}")

            if valid_frames >= movement_time_window and total_mouth_movement >= movement_threshold:
                frame_vis = draw_keypoints(frame.copy(), keypoints, pred_instances["keypoint_scores"], kp_thr=0.5)
                mmcv.imwrite(frame_vis, f'/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/img/111_frame_{frame_idx}_{ii}_valid.png')
                print("嘴巴有足够的运动痕迹")
            elif valid_frames >= movement_time_window:
                print("嘴巴的运动量不足，不满足要求")
                return None

        return mouth_movements
    
    def second_step(self, video_path, audio_path, file_name, opt, grounding_model, image_predictor, video_predictor, model_yolo, pipeline,pose_model):
        opt.reference = os.path.basename(video_path).split(".")[0]
        parentdir1 = os.path.basename(os.path.dirname(video_path))
        print('succussfully load video!!', video_path)
        vr = VideoReader(video_path)
        # frames = vr.get_batch(range(len(vr))).asnumpy()
        valid = False
        # 调用sam2来检测人脸，返回我所有的person - frame - bbox 
        person_bbox_dict, bbox_mask,video_segments,OBJECTS = process_item_person_2(model_yolo, video_path, vr, opt.saved_vid_root+"/person", grounding_model, image_predictor, video_predictor,"face",BOX_THRESHOLD)
        # 现在我需要采用循环的方法，利用retain-face来做提取
        all_person_ids = set()
        for frame_data in person_bbox_dict.values():
            all_person_ids.update(frame_data.keys())

        tracks = {pid: [] for pid in all_person_ids}
        for frame_idx in sorted(person_bbox_dict.keys()):
            frame_data = person_bbox_dict[frame_idx]
            for pid, bboxes in frame_data.items():
                if len(bboxes) > 0:
                    tracks[pid].append((frame_idx, bboxes[0]))

        alltracks = [(pid, tracks[pid]) for pid in sorted(tracks.keys())]
        alltracks_dict = {pid: track for pid, track in alltracks}

        # 这里需要将音频分段
        # opt.use_process_audio = True
        audio_path = file_name
        audio_data, sample_rate = librosa.load(audio_path, sr=16000)
        if opt.use_process_audio:
            process_audio = process_audio_files(audio_path, pipeline)
        #TODO process_audio 我设置一个开关，如果我要用就打开 不要用我就不开了 意思就是整段就一个说话人
        else:
            process_audio = get_time_speaker(audio_path, pipeline, use_segmentation=False)
        print(process_audio,"process_audioprocess_audioprocess_audio")
        
        global_data = {}
        for pid, track in alltracks:
            poses = {}
            masks = {}
            bboxes= {}
            pid_masks_full = bbox_mask.get(pid, {})
            for fidx, bbox in track:
                bboxes[fidx] = [int(x) for x in bbox]
                if not (0 <= fidx < len(vr)):
                    continue
                if fidx in pid_masks_full:
                    masks[fidx] = pid_masks_full[fidx]
                x1, y1, x2, y2 = map(int, bbox)
                frame = vr[fidx].numpy()
                face = frame[y1:y2, x1:x2]
                if face.size:
                    kpts, scs = pose_model(face)
                    kpts = kpts[0] if kpts.ndim == 3 else kpts
                    scs  = scs[0]  if scs.ndim == 2 else scs
                    abs_kps = [[x1+px, y1+py] for px, py in kpts]
                    poses[fidx] = {
                        "keypoints": abs_kps,
                        "scores":    scs.tolist()
                    }
            global_data[pid] = {"poses": poses, "masks": masks,"bboxes":bboxes }

        valid_sets = []
        time_speaker = process_audio["time_speaker"]
        speaker_ids = [seg[2] for seg in time_speaker]
        if len(set(speaker_ids)) != 1:
            is_continue = False
        else:
            is_continue = True
        if is_continue:
            for start_time, end_time, speaker_id in time_speaker:
                start_frame = int(round(start_time * opt.frame_rate))
                end_frame   = int(round(end_time * opt.frame_rate))
                best_conf  = -float("inf")
                valid = set()
                for pid, data in global_data.items():
                    track = next(t for p, t in alltracks if p == pid)
                    frame_idxs = [f for f in data["poses"].keys() if start_frame <= f <= end_frame]
                    if not frame_idxs:
                        continue
                    vidtracks  = crop_video_fan_based_time(alltracks_dict[pid], vr, frame_idxs)
                    track_audio = extract_audio_by_track(audio_data, frame_idxs)
                    offset, conf, _ = self.syncnet.evaluate(vidtracks, track_audio)
                    if (opt.min_offset <= offset <= opt.max_offset and conf >= opt.min_confidence):
                        # 这里还是要选择这种最好置信度的人
                        if conf > best_conf:
                            best_conf = conf
                            valid.add(pid)
                valid_sets.append(valid)
                print(valid_sets,"valid_setsvalid_setsvalid_sets")

            common_speakers = set.intersection(*valid_sets) if valid_sets else set()
            print(common_speakers,"common_speakerscommon_speakerscommon_speakers")

            # ——— 3. 唯一性判断 & 全程保存 ———
            if len(common_speakers) != 1:
                # print(f"无法唯一确定说话人，交集为 {common_speakers}，舍弃。")
                all_speaker_data = []
            else:
                selected_pid = common_speakers.pop()
                viz_data = {
                    selected_pid: global_data[selected_pid]
                }
                print(f"唯一说话人 PID={selected_pid}，开始导出全程标注。")
                
                # --- 1. 生成可视化视频 ---
                vis_dir  = os.path.join(opt.saved_vid_root, "visualization")
                os.makedirs(vis_dir, exist_ok=True)
                vis_path = os.path.join(vis_dir, f"{opt.reference}_vis.mp4")
                fps  = getattr(opt, 'frame_rate', vr.get_avg_fps())
                visualize_tracks(
                    video_reader=vr,
                    person_bbox_dict=person_bbox_dict,
                    all_speaker_data=viz_data,
                    output_path=vis_path,
                    fps=fps
                )
                print(f"可视化视频已保存到 {vis_path}")


                # --- 2. 按 mask / landmark 分开保存 JSONL ---
                jdir   = os.path.join(opt.saved_vid_root, "jsonl")
                os.makedirs(jdir, exist_ok=True)
                mask_j = os.path.join(jdir, f"{opt.reference}_mask.jsonl")
                pose_j = os.path.join(jdir, f"{opt.reference}_landmarks.jsonl")

                total_frames    = len(vr)
                mask_per_frame  = {}
                pose_per_frame  = {}

                for rec in viz_data.values():         
                    for fidx, rle in rec["masks"].items():
                        cnt = rle["counts"]
                        if isinstance(cnt, (bytes, bytearray)):
                            cnt = cnt.decode("utf-8")
                        mask_per_frame[fidx] = {
                            "size":   rle["size"],
                            "counts": cnt
                        }
                    for fidx, pts in rec["poses"].items():
                        pose_per_frame[fidx] = {
                            "keypoints": pts["keypoints"],
                            "scores":    pts["scores"]
                        }

                with open(mask_j, "w", encoding="utf-8") as mf, \
                    open(pose_j, "w", encoding="utf-8") as pf:
                    for fidx in range(total_frames):
                        m = mask_per_frame.get(fidx)
                        p = pose_per_frame.get(fidx)
                        mf.write(f"{fidx}:" + (json.dumps(m, ensure_ascii=False) if m else "null") + "\n")
                        pf.write(f"{fidx}:" + (json.dumps(p, ensure_ascii=False) if p else "null") + "\n")
                print(f"Masks 已保存到 {mask_j}")
                print(f"Landmarks 已保存到 {pose_j}")

        else: 
            os.remove(audio_path)
            failed_dir = os.path.join(opt.saved_vid_root, "failed_videos_tvshow_test_batch_0429")
            os.makedirs(failed_dir, exist_ok=True)
            dest_path = os.path.join(failed_dir, os.path.basename(video_path))
            try:
                shutil.move(video_path, dest_path)
                print(f"Video moved to failed dir: {dest_path}")
            except Exception as e:
                print(f"Failed to move video {video_path} to {failed_dir}: {e}")


    def __call__(self, item):
        if opt.is_local:
            vid_path = item['file_path']
        else:
            vid_path = item['file_path'][0]

        # try:
        output_wav, file_name = self.first_step(vid_path)
        self.second_step(vid_path, output_wav, file_name, opt,self.grounding_model, self.image_predictor, self.video_predictor, self.model_yolo,self.pipeline,self.pose_model)
        item['status'] = [1]
        # except Exception as e:
        #     print(f"!!!!!!!!! Error process {vid_path}")
        #     print('Reason:', e)
        #     item['status'] = [0]
        return item

parser = argparse.ArgumentParser(description='human segmentation')
parser.add_argument('--input_csv_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/FLN/2-input.csv')
parser.add_argument('--output_csv_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/FLN/0507-test/2-test-out.csv')
parser.add_argument('--initial_syncnet', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/data/syncnet_v2.model', help='Path to the SyncNet model.')
parser.add_argument('--face_record',  type=str, default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/FLN/0507-test/face_record',  help='path of face_detection jsonl file saved')
parser.add_argument('--store_dir', default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/FLN/0507-test/saved_vid_root/store_dir")
parser.add_argument('--saved_vid_root', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/FLN/0507-test/saved_vid_root/')
parser.add_argument('--log_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/FLN/0507-test/log/test.log', help="日志地址")
parser.add_argument("--ray_log_dir", type=str, default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_virtual/log/ray_log/test_batch_0429/log/ray_log_nice/")

parser.add_argument('--use_process_audio', type=bool, default=False)

parser.add_argument("--det-config", 
                    default="/home/ubuntu/MyFiles/liujie/sapiens/pose/demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person_no_nms.py", 
                    help="Config file for detection")
parser.add_argument("--det-checkpoint", 
                    default="/home/ubuntu/MyFiles/liujie/sapiens/ckpts/sapiens/sapiens_lite_host/torchscript/detector/checkpoints/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth", 
                    help="Checkpoint file for detection")

parser.add_argument("--disable_detailed_pbar", action='store_true')
parser.add_argument('--min_track', type=int, default=1, help='Minimum track length')
parser.add_argument("--flac_file", action='store_true')
parser.add_argument('--crop_scale',     type=float, default=0.40, help='Scale bounding box')
parser.add_argument("--pcm_type", type=str, default='PCM_24')
parser.add_argument("--use_tta", action='store_true')
parser.add_argument('--frame_rate', type=int, default=25, help='')
parser.add_argument('--batch_size', type=int, default=1, help='')
parser.add_argument('--vshift', type=int, default=10, help='')
parser.add_argument('--is_local', type=bool, default=True)
parser.add_argument('--num_failed_det', type=int, default=25,   help='Number of missed detections allowed before tracking is stopped')
parser.add_argument('--min_face_size',  type=int, default=100,  help='Minimum face size in pixels')
parser.add_argument('--max_offset',  type=int, default=6,  help='Max Video-Audio offset')
parser.add_argument('--min_offset',  type=int, default=-6,  help='Min Video-Audio offset')
parser.add_argument('--min_confidence',  type=int, default=1.0,  help='Minimum confidence value')
opt = parser.parse_args()

# if __name__ == '__main__':
#     os.makedirs(os.path.dirname(opt.log_path), exist_ok=True,mode=0o777)
#     logging.basicConfig(
#             filename=opt.log_path,
#             level=logging.INFO,
#             format='%(asctime)s - %(levelname)s - %(message)s'
#         )
#     os.makedirs(os.path.dirname(opt.ray_log_dir), exist_ok=True,mode=0o777)

#     if opt.is_local:
#         samples = list(csv.DictReader(open(opt.input_csv_path, "r", encoding="utf-8-sig")))
#         distributed_state = PartialState()
#         device_id = distributed_state.local_process_index
#         device = f"cuda:{device_id}"
#         pred = Worker()
#         with distributed_state.split_between_processes(samples, apply_padding=True) as sample:
#             for item in sample:
#                 pred(item)

#     else:
#         csv_path = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_teethandmouth/data/test_batch_0429/test.csv"
#         ds = ray.data.read_csv(csv_path)
#         # 第一阶段：读取视频数据，分配 CPU 资源
#         ds = ds.map_batches(stage1_read, num_cpus=1,concurrency=1)
#         # # 第二阶段：算法处理阶段
#         ds = ds.map_batches(stage2_algorithm, num_gpus=1, batch_size=1,concurrency=1)
#         # # 第三阶段：输出结果阶段
#         ds = ds.map_batches(stage3_output, batch_format="pyarrow", num_cpus=1)
#         ds.write_json("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_teethandmouth/log/log1.jsonl")

if __name__ == '__main__':
    os.makedirs(os.path.dirname(opt.log_path), exist_ok=True,mode=0o777)
    logging.basicConfig(
            filename=opt.log_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
    os.makedirs(os.path.dirname(opt.ray_log_dir), exist_ok=True,mode=0o777)

    if opt.is_local:
        samples = list(csv.DictReader(open(opt.input_csv_path, "r", encoding="utf-8-sig")))
        distributed_state = PartialState()
        device_id = distributed_state.local_process_index
        device = f"cuda:{device_id}"
        pred = Worker()
        with distributed_state.split_between_processes(samples, apply_padding=True) as sample:
            for item in sample:
                pred(item)

    else:
        ray.init(
            address="auto",
            runtime_env={
                "env_vars": {
                    "PYTHONPATH": ":".join([
                        "/home/ubuntu/Grounded-SAM-2",
                        "/home/ubuntu/Grounded-SAM-2/grounding_dino",
                        "/home/ubuntu/MyFiles/haoran/code",
                        "/home/ubuntu/MyFiles/haoran/code/Data_process_talking",
                        "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmpose-main",
                        "/home/ubuntu/MyFiles/haoran/code/Music-Source-Separation-Training",
                        "/home/ubuntu/MyFiles/haoran/code/syncnet_python-master",
                        "/home/ubuntu/MyFiles/ruidi/syncnet_python",
                    ]),
                    "HF_ENDPOINT": "https://hf-mirror.com",
                }
            }
        )
        samples = ray.data.read_csv(opt.input_csv_path)
        predictions = samples.map_batches(
            Worker,
            num_gpus=1,
            batch_size=1,
            concurrency=23,
        )
        predictions.write_csv(opt.ray_log_dir)