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
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# sys.path.insert(0, "/home/ubuntu/Grounded-SAM-2")
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/")
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking")
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/mmpose-main")
# sys.path.insert(0, "/home/ubuntu/Grounded-SAM-2/grounding_dino")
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

def load_model_pose(face_only: bool = True):
    device  = 'cuda'
    backend = 'onnxruntime'
    wholebody = Wholebody(
        to_openpose=True,
        mode="performance",
        backend=backend,
        device=device
    )
    face_start = 25
    face_n     = 68
    if face_only:
        def pose_face(img):
            kpts_out, scores_out = wholebody(img)
            kpts = kpts_out[0] if isinstance(kpts_out, (list, tuple)) else kpts_out
            scores = scores_out[0] if isinstance(scores_out, (list, tuple)) else scores_out
            if kpts.ndim == 2:
                kpts = kpts[None, ...]
            if scores.ndim == 1:
                scores = scores[None, ...]
            kp68 = kpts[0, face_start:face_start+face_n, :2]
            sc68 = scores[0, face_start:face_start+face_n]
            return kp68, sc68
        return pose_face
    else:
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

def run_one(path, model, config, device, verbose=False):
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
    full_result = []
    for mix in track_proc_list:
        waveforms = demix(config, model, mix, device, pbar=not False, model_type="mel_band_roformer")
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
    for frame_idx in range(0, len(vr), 5):
        frame_np = vr[frame_idx].numpy()
        if tag.lower() == "face":
            boxes, confs, labels = predict(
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

    print(person_num,"person_numperson_numperson_num")

    if person_num > 3 or person_num < 1:
        return bbox_dict, mask_dict, video_segments, OBJECTS

    for frame_idx in range(0, len(vr), 5):
        image_source = vr[frame_idx].numpy()
        image = load_image(image_source) 
        
        boxes, confidences, labels = predict(
            model=grounding_model,
            image=image,
            caption=TEXT_PROMPT,
            box_threshold=BOX_THRESHOLD_1,
            text_threshold=TEXT_THRESHOLD,
        )
        
        if len(boxes) >= person_num:
            h, w, _ = image_source.shape
            boxes = boxes * torch.Tensor([w, h, w, h])
            input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()
            confidences = confidences.numpy().tolist()
            OBJECTS = labels

            for object_id, (label, box) in enumerate(zip(OBJECTS, input_boxes), start=1):
                _, out_obj_ids, out_mask_logits = video_predictor.add_new_points_or_box(
                    inference_state=inference_state,
                    frame_idx=frame_idx,
                    obj_id=object_id,
                    box=box,
                )

            for out_frame_idx, out_obj_ids, out_mask_logits in video_predictor.propagate_in_video(inference_state):
                video_segments[out_frame_idx] = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }

            break

    # last_name = os.path.basename(vid_path)
    # visualize(vid_path, video_segments, fps, out_width, out_height, f"/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/img/test_{last_name}.mp4", vr, OBJECTS)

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
        self.syncnet.loadParameters("/home/ubuntu/MyFiles/ruidi/ClipValidation/data/syncnet_v2.model")
        # self.detector = S3FD("cuda")

        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=os.getenv("HF_TOKEN"),
        )
        self.pipeline.to(torch.device("cuda"))

        self.pose_model = load_model_pose()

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

    def first_step(self, vid_path, vid_saved_files):
        separation_data = run_one(vid_path, self.model, self.config, self.device)
        saved_files = self.save_results(separation_data, vid_saved_files)
        for sep_file in saved_files:
            output_wav, file_name = SE(sep_file, self.myClearVoice)
        return output_wav, file_name

    def second_step(self, video_path, audio_path, file_name, grounding_model, image_predictor, video_predictor, model_yolo, pipeline,pose_model,vid_saved_files,use_process_audio=False,fps=25,max_offset=6,min_offset=-6):
        reference = os.path.basename(video_path).split(".")[0]
        print('succussfully load video!!', video_path)
        vr = VideoReader(video_path)
        # frames = vr.get_batch(range(len(vr))).asnumpy()
        valid = False
        # 调用sam2来检测人脸，返回我所有的person - frame - bbox 
        person_bbox_dict, bbox_mask,video_segments,OBJECTS = process_item_person_2(model_yolo, video_path, vr, vid_saved_files+"/person", grounding_model, image_predictor, video_predictor,"face",BOX_THRESHOLD)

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
        print(alltracks,"alltracksalltracksalltracks")

        # 这里需要将音频分段
        # use_process_audio = True
        audio_path = file_name
        audio_data, sample_rate = librosa.load(audio_path, sr=16000)
        if use_process_audio:
            process_audio = process_audio_files(audio_path, pipeline)
        #TODO process_audio 我设置一个开关，如果我要用就打开 不要用我就不开了 意思就是整段就一个说话人
        else:
            process_audio = get_time_speaker(audio_path, pipeline, use_segmentation=False)
        # 删除audio_path
        if os.path.exists(audio_path):
            os.remove(audio_path)
        
        # ——— 1. 全局采集每个 pid 的每帧 mask 和 pose ———
        global_data = {}  # pid -> {"poses": {fidx: {...}}, "masks": {fidx: rle}}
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
                        "keypoints":abs_kps,
                        "scores":scs.tolist(),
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
                start_frame = int(round(start_time * fps))
                end_frame   = int(round(end_time * fps))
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
                    if (min_offset <= offset <= max_offset or conf >= 1.2):  # confidence = 1.2
                        # 这里还是要选择这种最好置信度的人
                        if conf > best_conf:
                            best_conf = conf
                            valid.add(pid)
                valid_sets.append(valid)
                print(valid_sets,"valid_setsvalid_setsvalid_sets")

            common_speakers = set.intersection(*valid_sets) if valid_sets else set()

            # ——— 3. 唯一性判断 & 全程保存 ———
            if len(common_speakers) != 1:
                print(f"无法唯一确定说话人，交集为 {common_speakers}，舍弃。")
                viz_data = {}
            else:
                selected_pid = common_speakers.pop()
                viz_data = {
                    selected_pid: global_data[selected_pid]
                }
                
                # --- 1. 生成可视化视频 ---
                vis_dir  = os.path.join(vid_saved_files, "visualization")
                os.makedirs(vis_dir, exist_ok=True)
                vis_path = os.path.join(vis_dir, f"{reference}_vis.mp4")
                fps  = 25
                visualize_tracks(
                    video_reader=vr,
                    person_bbox_dict=person_bbox_dict,
                    all_speaker_data=viz_data,
                    output_path=vis_path,
                    fps=fps
                )
                print(f"可视化视频已保存到 {vis_path}")

                total_frames = len(vr)
                keypoints_list,bbox_list = collect_pose_and_bbox_info(viz_data, total_frames)
                return keypoints_list,bbox_list

        # else: 
        #     # os.remove(audio_path)
        #     failed_dir = os.path.join(opt.saved_vid_root, "failed_videos_tvshow_test_batch_0429")
        #     os.makedirs(failed_dir, exist_ok=True)
        #     dest_path = os.path.join(failed_dir, os.path.basename(video_path))
        #     try:
        #         shutil.move(video_path, dest_path)
        #         print(f"Video moved to failed dir: {dest_path}")
        #     except Exception as e:
        #         print(f"Failed to move video {video_path} to {failed_dir}: {e}")

    def __call__(self, vid_path, vid_saved_files="./vid_saved_files"):
        os.makedirs(vid_saved_files,exist_ok=True)
        print(vid_saved_files,"vid_saved_filesvid_saved_filesvid_saved_files")
        output_wav, file_name = self.first_step(vid_path,vid_saved_files)
        list = self.second_step(vid_path, output_wav, file_name, self.grounding_model, self.image_predictor, self.video_predictor, self.model_yolo,self.pipeline,self.pose_model,vid_saved_files)
        print(output_wav,"output_wavoutput_wavoutput_wav")
        # except Exception as e:
        #     print(f"!!!!!!!!! Error process {vid_path}")
        #     print('Reason:', e)
        #     item['status'] = [0]
        return list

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

def collect_pose_and_bbox_info(viz_data, total_frames):
    pose_per_frame = {}
    bbox_per_frame = {}
    keypoint_list = {}
    bbox_list = {}

    for rec in viz_data.values():
        for fidx, pts in rec["poses"].items():
            pose_per_frame.setdefault(fidx, []).append(pts["keypoints"])
        for fidx, box in rec["bboxes"].items():
            bbox_per_frame.setdefault(fidx, []).append(box)

    for fidx in range(total_frames):
        keypoint_list[fidx] = pose_per_frame.get(fidx, [])
        bbox_list[fidx] = bbox_per_frame.get(fidx, [])

    return keypoint_list, bbox_list

audio_extract = Worker()