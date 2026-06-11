# -- coding: utf-8 --
import json
import logging
import os
import re
import subprocess
import time
import cv2
import mmcv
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
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/syncnet_python-master")
# from models.common import DetectMultiBackend 
from yolov91.yolov9.models.common import DetectMultiBackend
from yolov91.yolov9.utils1.plots import Annotator, colors, save_one_box
from yolov91.yolov9.utils1.torch_utils import select_device, smart_inference_mode
from yolov91.yolov9.utils1.general import (LOGGER, Profile, check_file, check_img_size, check_imshow, check_requirements, colorstr, cv2,
                           increment_path, non_max_suppression, print_args, scale_boxes, strip_optimizer, xyxy2xywh)
from process_for_tvshow.pipeline.utils import *
from ProcessVideo_ray import crop_video, extract_track_audio, track_shot, inference_faces,crop_video_for_track
from scipy.io import wavfile
from SyncNetInstance import *
from detectors import S3FD
from clearvoice.clearvoice import ClearVoice
import easyocr
from utils import demix, get_model_from_config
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
import argparse
from typing import Tuple
from pyannote.audio import Pipeline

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

def restore_to_original_resolution(resized_bbox, resize_scale_x, resize_scale_y):
    """
    将 bbox 从缩放后的分辨率还原到原始分辨率
    :return: 还原后的 bbox
    """
    x_min, y_min, x_max, y_max = resized_bbox
    original_bbox = [
        int(x_min / resize_scale_x),
        int(y_min / resize_scale_y),
        int(x_max / resize_scale_x),
        int(y_max / resize_scale_y),
    ]
    return original_bbox

def cal_max_bbox(bboxes):

    if not bboxes:
        return None
    # 初始化最大包围框的边界
    x_min, y_min, x_max, y_max = float('inf'), float('inf'), float('-inf'), float('-inf')

    # 遍历每个边界框，更新最大包围框的边界
    for bbox in bboxes:
        x_min = min(x_min, bbox[0])
        y_min = min(y_min, bbox[1])
        x_max = max(x_max, bbox[2])
        y_max = max(y_max, bbox[3])

    return [x_min, y_min, x_max, y_max]

def calculate_IOU_for_handthins(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0

def convert_polygon_to_bbox(polygon):
    """
    将多边形框转换为矩形边界框。
    polygon: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
    return: [x_min, y_min, x_max, y_max]
    """
    x_coords = [point[0] for point in polygon]
    y_coords = [point[1] for point in polygon]
    return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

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
    '''
    计算两个框之间的IOU
    :param box1: 其中一个box (1,1,1,1) 或者 [[37.0, 184.0], [138.0, 184.0], [138.0, 202.0], [37.0, 202.0]]
    :return: IOU
    '''
    if isinstance(box1[0], list):  # 检查是否是点列表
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


def check_video_in_csv(video_path, csv_file):
    try:
        df = pd.read_csv(csv_file)
        if video_path in df['video_path'].values:
            return True
    except Exception as e:
        logging.error(f"Error reading CSV file {csv_file}: {e}")
    return False

def delete_video(video_path):
    if os.path.exists(video_path):
        try:
            subprocess.run(["sudo", "rm", "-f", video_path], check=True)
            logging.info(f"Deleted video: {video_path}")
        except Exception as e:
            logging.warning(f"Failed to delete {video_path}: {e}")

def cut_person_det(video_path, opt, grounding_model,image_predictor,video_predictor):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # 首先需要使用syncnet过滤一遍，offset过大啊啥的都不要

    try:
    # 读取视频信息
        vr, total_frame, height, width = read_video_with_decord(video_path, use_gpu=False)
        logging.info(f"Processing video: {video_path}, width: {width}, height: {height}")
        out_width, out_height = vr[0].shape[1], vr[0].shape[0]
        fps = vr.get_avg_fps()  # 获取视频帧率

    except Exception as e:
        logging.error(f"Error loading video {video_path}: {e}")
        return

    # 调整分辨率比例 - 固定大小
    resize_scale = float(opt.resized_height / height)
    resized_height = opt.resized_height
    resized_width = int(width * resize_scale)
    body_boxs = []  # 人体框
    is_valid = True

    inference_state = video_predictor.init_state(video_path=video_path)
    person_bbox_dict, bbox_mask,video_segments,OBJECTS = process_item_person(device, video_path, vr, opt.saved_vid_root+"/person", grounding_model, image_predictor, video_predictor,"lip",BOX_THRESHOLD,inference_state)
    # save_vis_file_path = os.path.join("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_virtual/data/batch-1/2-output/", '{}_{}.mp4'.format(f"{video_name}", "sam2_vis"))
    # visulaize(video_path, video_segments, fps, out_width, out_height, save_vis_file_path, vr, OBJECTS)

    if person_bbox_dict == None:
        delete_video(video_path)
        return

    for frame_idx in range(total_frame):

        if frame_idx % opt.face_frame_interval == 0:

            if frame_idx not in person_bbox_dict:
                is_valid = False
                break
            
            person_bboxes = person_bbox_dict[frame_idx]
            person_bboxes = [person_bboxes]
            if len(person_bboxes) != 1:
                is_valid = False
                break
            human_bbox_resized = judge_valid_points(person_bboxes)
            body_boxs.append(human_bbox_resized)

    if not is_valid:
        delete_video(video_path)
    else:
        return


def process_item_person(device, vid_path ,vr, saved_vid_root, grounding_model, image_predictor, video_predictor,tag,BOX_THRESHOLD_1,inference_state):
    TEXT_PROMPT = f"{tag}."
    bbox_dict = {}
    fps = vr.get_avg_fps()
    out_width, out_height = vr[0].shape[1], vr[0].shape[0]
    video_segments = {}
    bbox_info = {}
    mask_dict = {}
    OBJECTS = []

    for frame_idx in range(0, len(vr), 5):
        image_source = vr[frame_idx].numpy()  # RGB
        image = load_image(image_source)

        boxes, confidences, labels = predict(
            model=grounding_model,
            image=image,
            caption=TEXT_PROMPT,
            box_threshold=BOX_THRESHOLD_1,
            text_threshold=TEXT_THRESHOLD,
        )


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

        class_id_to_label = {i: label for i, label in enumerate(labels)}
        break

    for frame_idx, segments in video_segments.items():
        object_ids = list(segments.keys())
        masks = list(segments.values())
        masks = np.concatenate(masks, axis=0)

        # 创建 Detections 对象
        detections = sv.Detections(
            xyxy=sv.mask_to_xyxy(masks),  # (n, 4) 格式的边界框
            mask=masks,  # (n, h, w) 格式的掩码
            class_id=np.array(object_ids, dtype=np.int32),  # 物体ID
        )

        for i, obj_id in enumerate(object_ids):
            bbox = detections.xyxy[i]
            class_id = detections.class_id[i]

            # 存储 bbox
            if frame_idx not in bbox_dict:
                bbox_dict[frame_idx] = bbox.tolist()

            # 存储 mask
            mask = detections.mask[i]
            rle = mask_util.encode(np.asfortranarray(mask))
            rle['counts'] = rle['counts'].decode('utf-8')
            if frame_idx not in mask_dict:
                mask_dict[frame_idx] = rle

    return bbox_dict,mask_dict,video_segments,OBJECTS


def visulaize(vid_path,video_segments,fps,out_width,out_height,save_vis_file_path,vr,OBJECTS):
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

def process_audio_files(wav_paths, pipeline, output_dir, batch_num):

    time_speaker = []
    wav_path = wav_paths

    try:
        annotations = pipeline(wav_path)
        for turn, _, speaker in annotations.itertracks(yield_label=True):
            speaker_idx = int(speaker[-1])
            curr_ = [float(f"{turn.start:.1f}"), float(f"{turn.end:.1f}"), speaker_idx]
            time_speaker.append(curr_)
    except Exception as e:
        logging.error(f"Error processing {wav_path}: {e}")
        time_speaker = []

    # 统计每个说话人的总时长
    # speaker_duration = {}
    # for segment in time_speaker:
    #     speaker = segment[2]
    #     duration = segment[1] - segment[0]
    #     speaker_duration[speaker] = speaker_duration.get(speaker, 0) + duration

    # # 获取最长说话人的 ID
    # if speaker_duration:
    #     main_speaker_id = max(speaker_duration, key=speaker_duration.get)
    # else:
    #     main_speaker_id = -1  # 无有效说话人数据

    # 融合间隔较短的最长说话人数据
    time_speaker = merge_time_speaker_intervals(time_speaker, tolerance=3.0)

    # 丢弃时长不足2s的片段
    time_speaker = [seg for seg in time_speaker if seg[1] - seg[0] >= 2]

    return{
        "time_speaker":time_speaker,
    }

    # # 输出文件名
    # base_name = os.path.splitext(os.path.basename(wav_path))[0]
    # output_file = os.path.join(output_dir, f"{base_name}.csv")

    # # 保存结果到单独的 CSV 文件
    # with open(output_file, mode="w", newline="", encoding="utf-8") as csvfile:
    #     fieldnames = ["video_name", "time_speaker", "main_speaker_id","flag"]
    #     writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    #     writer.writeheader()

    #     video_path =  get_moss_path(wav_path, batch_num)

    #     writer.writerow(
    #         dict(
    #             video_name=video_path,
    #             time_speaker=time_speaker,
    #             main_speaker_id=main_speaker_id,
    #             flag=0
    #         )
    #     )

class Worker:
    def __init__(self):

        '''
        大体流程：
        1. 先增强，再过滤，再判断
        1. 使用声源分离和增强,拿纯人声的wav和视频结合
        利用process_audio_files来判断有几个声音，判断
        3. 增强 判断有几个声音 遍历生源，遍历

        2. 使用gounded-sam2检测嘴部mask,得到一个个小视频,使用syncnet分别计算得到参数,置信度过低计算帧之间mask的面积变化
        3. 保存结果,即筛选音画不同步,多人的场景可以,但是只能一个人说话,需要说话人的mask
        '''

        # self.grounding_model = load_model(
        #     model_config_path=GROUNDING_DINO_CONFIG, 
        #     model_checkpoint_path=GROUNDING_DINO_CHECKPOINT,
        #     device="cuda"
        # )
        # model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
        # sam2_checkpoint = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/samurai/sam2/checkpoints/sam2.1_hiera_large.pt"

        # self.video_predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint)
        # sam2_image_model = build_sam2(model_cfg, sam2_checkpoint)
        # self.image_predictor = SAM2ImagePredictor(sam2_image_model)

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

        # self.pipeline = Pipeline.from_pretrained(
        #     "pyannote/speaker-diarization-3.1",
        #     use_auth_token=os.getenv("HF_TOKEN"),
        # )
        # self.pipeline.to(torch.device("cuda"))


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

            output_file = os.path.join(save_folder, f"{file_name}_{instr}.wav")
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
        

        # pose_estimator.cfg.visualizer.radius = 3
        # pose_estimator.cfg.visualizer.alpha = 0.8
        # pose_estimator.cfg.visualizer.line_width = 1
        # visualizer = VISUALIZERS.build(pose_estimator.cfg.visualizer)
        # visualizer.set_dataset_meta(pose_estimator.dataset_meta, skeleton_style="mmpose")
        # USE_TORCHSCRIPT = '_torchscript' in pose_checkpoint
        # pose_estimator = load_model_mm(pose_checkpoint, USE_TORCHSCRIPT)

        video_writer = None
        pred_instances_list = []
        frame_idx = 0

        for frame_idx in range(len(vidtracks)):
            frame = vidtracks[frame_idx]
            pred_instances = process_one_image(opt, frame, detector,pose_estimator)

            for value in pred_instances.items():
                print(value,"pred_instancespred_instancespred_instances")

            # frame_vis = draw_pose(frame,pred_instances)
            frame_vis = draw_keypoints(frame.copy(), pred_instances["keypoints"], pred_instances["keypoint_scores"], kp_thr=0.2)
            mmcv.imwrite(frame_vis, f'/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/img/output_frame_{frame_idx}_{ii}.png')

        #     visualizer.add_datasample(
        #         'Data_process_talking/process_for_tvshow',
        #         frame,
        #         data_sample=pred_instances,
        #         draw_gt=False,
        #         draw_heatmap=False,
        #         draw_bbox=False,
        #         show_kpt_idx=False,
        #         skeleton_style=False,
        #         show=True,)
        
        # frame_vis = visualizer.get_image()
        # mmcv.imwrite(frame_vis, '/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/output_frame.png')
        # cv2.imwrite('/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/output_frame.png', frame_vis)

    
        # if pred_instances is not None and len(pred_instances) > 0:
        #     instance = pred_instances[0]
        #     if 'keypoints' in instance:
        #         keypoints = instance['keypoints']  # 假设 shape 为 (K, 3)
        #         mouth_kps = keypoints[mouth_indices, :2]  # 取嘴部关键点坐标（x, y）
                
        #         # 如果上一帧存在嘴部关键点，则计算差异
        #         if prev_mouth is not None:
        #             diff = np.linalg.norm(mouth_kps - prev_mouth, axis=1).mean()
        #             cv2.putText(frame_vis, f'Mouth change: {diff:.2f}', (50, 50),
        #                         cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        #         # 更新上一帧的嘴部关键点
        #         prev_mouth = mouth_kps.copy()
        #     else:
        #         prev_mouth = None
        # else:
        #     prev_mouth = None
        
    def second_step(self, video_path, audio_path, file_name, opt):
        opt.reference = os.path.basename(video_path).split(".")[0]
        parentdir1 = os.path.basename(os.path.dirname(video_path))
        print('succussfully load video!!', video_path)
        vr = VideoReader(video_path)
        frames = vr.get_batch(range(len(vr))).asnumpy()

        weights = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/yolov91/yolov9/best.pt"
        device = 'cpu'
        device = select_device(device)
        print(device,"devicedevicedevice")
        model = DetectMultiBackend(weights, device=device, dnn=False, data="data/coco.yaml", fp16=False)

        # faces = inference_faces(self.detector, frames)
        # print(faces,"facesfacesfacesfaces")
        # alltracks = []
        # alltracks.extend(track_shot(opt,faces))
        seen = 0
        dt = (Profile(), Profile(), Profile())
        for frame_idx in range(len(vr)):
            # frame = vr[frame_idx].asnumpy()
            # faces = model(frame, augment=False, visualize=False)

            with dt[0]:
                frame = vr[frame_idx].asnumpy()  # Assuming frame is a numpy ndarray
                annotator = Annotator(frame, line_width=3, example=str("{0: 'face'}"))
                print(frame.shape,"frameframe")
                original_size = frame.shape[:2]
                transform = T1.Compose([
                    T1.ToPILImage(),            
                    T1.Resize((640, 640)),  
                    T1.ToTensor(),           
                ])
                frame_resized = transform(frame)
                im = frame_resized.float().to(model.device)
                im /= 255.0
                im = im.unsqueeze(0) 

            with dt[1]:
                visualize = False  # Set visualize to False, unless you want to visualize the results
                pred = model(im, augment=False, visualize=visualize)  # Run model inference
            # if isinstance(faces, torch.Tensor):
            # # Resize the output (faces) back to the original dimensions
            #     restore_transform = T1.Compose([
            #         T.Resize(original_size),  # Resize back to the original size
            #     ])
            #     faces = restore_transform(faces)
            # # print(faces[0].shape,"123321")

            print(len(pred),"lennnnn")
            print(pred[0][0].shape,"123321")
            print(len(pred[0]),"2222222222")

            with dt[2]:
                pred = non_max_suppression(pred, 0.25, 0.45, None, False, max_det=1000)
            
            for i, det in enumerate(pred):  # per image
                seen += 1
                print(len(det),"1233212222")
                # p, im0, frame = path, im0s.copy(), getattr(dataset, 'frame', 0)
                if len(det):
                    # for *xyxy, conf, cls in reversed(det):
                    #     print(xyxy,"xyxyxyxyx")
                    # print(type(det),"typeeeeeeeeeeee")
                    # print(len(det),"123321")
                    print(len(det),'123')
                    print(len(det[0]),'2')
                    print(det[0].shape,'3')
                    if isinstance(det[0], torch.Tensor):
                        det = torch.stack(det)
                    else:
                        det = torch.tensor(det)
                    print(len(det),'123')
                    print(len(det[0]),'2')
                    print(det[0].shape,'3')
                    # # 将检测框从模型输入尺寸（im.shape[2:]）缩放到原图尺寸（im0.shape）
                    # print(frame.shape,"frame.shapeframe.shape")
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], frame.shape).round()
                    # det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], frame.shape[:2]).round()
                    
                    # 打印结果：统计每个类别的检测数量
                    for c in det[:, 5].unique():
                        n = (det[:, 5] == c).sum()  # 统计类别 c 的检测数目
                        print(n,"nnnnnnnnnn")
                        s  = "3 person"  # 添加到输出字符串中，例如 "3 person, "

                    # 写入检测结果以及绘制检测框
                    for *xyxy, conf, cls in reversed(det):
                        c = int(cls)  # 将类别转换为整数
                        label = "label"
                        annotator.box_label(xyxy, label)  # 在图像上绘制检测框和标签

            processed_faces = []
            for face in faces:
                if isinstance(face, list):
                    if len(face) > 0 and isinstance(face[0], list):
                        face = [torch.tensor(item) for item in face]
                    elif len(face) > 0 and not isinstance(face[0], torch.Tensor):
                        face = [torch.tensor(item) for item in face]
                    face = torch.stack(face)
                if hasattr(face, 'cpu'):
                    face = face.cpu().detach()
                if isinstance(face, torch.Tensor) and face.ndim == 4 and face.shape[0] == 1:
                    face = face.squeeze(0)
                if isinstance(face, torch.Tensor) and face.ndim == 3 and face.shape[0] == 3:
                    face = face.permute(1, 2, 0)
                    face_np = face.numpy()
                elif isinstance(face, np.ndarray):
                    if face.ndim == 3 and face.shape[0] == 3:
                        face_np = np.transpose(face, (1, 2, 0))
                    else:
                        face_np = face
                else:
                    face_np = np.array(face)

                processed_faces.append(face_np)


            # Create an output directory if it doesn't exist
            output_dir = '/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/img'
            os.makedirs(output_dir, exist_ok=True)

            import matplotlib.pyplot as plt
            # Save each processed face image
            for idx, face in enumerate(processed_faces):
                # Clip values to [0,1] if needed and scale to 0-255 for saving
                face = np.clip(face, 0, 1)
                face_uint8 = (face * 255).astype(np.uint8)
                output_path = os.path.join(output_dir, f"face_{idx}.png")
                plt.imsave(output_path, face_uint8)
                print(f"Saved face image to {output_path}")

            for inst in faces:
                bbox = inst.get('bboxes')
                if bbox is None:
                    continue
                bbox = np.array(bbox).flatten()
                if bbox.size < 4:
                    continue
                x1, y1, x2, y2 = bbox[:4]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                conf = inst.get('conf', 0)
                cv2.putText(frame, f"{conf:.2f}", (int(x1), int(y1)-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
            save_path = os.path.join("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/img", f"frame_{frame_idx:04d}_1111111.jpg")
            cv2.imwrite(save_path, frame)
                    

        # 这里的faces我需要根据人去存放，有几个人就有多长的faces

        # Convert video and detect scenes
        #avi_video = convert_to_avi(opt, video_path)
        #scene = scene_detection(avi_video, self.content_detector)
        
        # Initialize tracking variables
        # alltracks = []
        vidtracks = []
        
        # Read audio
        audio_path = file_name
        audio_data, sample_rate = librosa.load(audio_path, sr=16000)

        # Process track frames
        # if len(faces) >= opt.min_track:
        #     alltracks.extend(track_shot(faces, opt))

        print(len(alltracks),"alltracksalltracksalltracks")
        
        # Process each track
        for ii, track in enumerate(alltracks):
            print(track,"tracktracktrack")
            print(len(track),"lennnnnnnn")
            vidtracks = crop_video_for_track(opt, track, frames)
            track_audio = extract_track_audio(audio_data, track, opt.frame_rate)
            print(vidtracks,"vidtracksvidtracksvidtracks")

            print(len(vidtracks),"len(vidtracks)len(vidtracks)")

            # if vidtracks is None or (hasattr(vidtracks, 'size') and vidtracks.size == 0) or (hasattr(vidtracks, '__len__') and len(vidtracks) == 0):
            #     print(f"Track {ii} has no valid video frames, skipping.")
            #     continue

            # # Evaluate sync
            # offset, conf, dist = self.syncnet.evaluate(
            #     opt,
            #     video_frames=vidtracks,
            #     audio_data=track_audio
            # )

            # valid = (opt.min_offset <= offset <= opt.max_offset and conf >= opt.min_confidence)
            # print(len(vidtracks),"vidtracksvidtracksvidtracks")

            # # if valid :
            # #     # 检测嘴角关键点情况
            # #     mouth_valid = det_mouth_keypoints(vidtracks, opt)
            # # build detector

            # print("11111111111222")
            # self.detect_mouth_keypoint(vidtracks,ii)
            

            # # Save face detection results if needed
            # if hasattr(opt, 'face_record') and valid:
            #     os.makedirs(opt.face_record, exist_ok=True)
            #     face_result_file = os.path.join(
            #         opt.face_record,
            #         f"{opt.reference}.jsonl"
            #     )
            #     with open(face_result_file, 'w') as f:
            #         for frame_faces in faces:
            #             result = {
            #                 'video_id': opt.reference,
            #                 'faces': frame_faces
            #             }
            #             json.dump(result, f)

            # if valid:
            #     item['offset'] = [offset]
            #     item['conf'] = [conf]
            #     item['status'] = [1]
            # else:
            #     item['offset'] = [offset]
            #     item['conf'] = [conf]
            #     item['status'] = [0]
            # print(item)

        return item
    
    # def recongnition(self, wav_path):
    #     data = process_audio_files(wav_path, self.pipeline)
    #     return data
            

    def __call__(self, item):
        if opt.is_local:
            vid_path = item['file_path']
        else:
            vid_path = item['file_path'][0]

        output_wav, file_name = self.first_step(vid_path)

        # z首先增强  然后判断几个说话人 分段  
        # data = self.recongnition(output_wav)
        # print(data)

        print(output_wav,"output_wavoutput_wavoutput_wav")
        print(file_name,"file_namefile_namefile_namefile_name")
        item = self.second_step(vid_path, output_wav, file_name, opt)
        print(item)

        return item

# class stage1_read:
#     def __init__(self):
#         self.model = 
#         self.config = 

#     def __call__(self, *opt, **kwds):
#         # 首先利用cpu进行生源增强
#         separation_data = run_one(vid_path, self.model, opt, self.config, self.device)
#         # Step 2: 保存分离结果
#         saved_files = self.save_results(separation_data, opt.store_dir)
#         # Step 3: 对每个分离结果进行语音增强
#         for sep_file in saved_files:
#             enhanced_audio, output_file = SE(sep_file, self.myClearVoice)

'''
1. 增强 
2. 置信度筛选
3. 
'''

parser = argparse.ArgumentParser(description='human segmentation')
parser.add_argument('--input_csv_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/batch-1/test/test.csv')
parser.add_argument('--initial_syncnet', type=str, default='/home/ubuntu/MyFiles/ruidi/ClipValidation/data/syncnet_v2.model', help='Path to the SyncNet model.')
parser.add_argument('--face_record',  type=str, default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/batch-1/test/face_record',  help='path of face_detection jsonl file saved')
parser.add_argument('--record_path',  type=str, default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/batch-1/test/record_path',  help='log file of video judgement')
parser.add_argument('--store_dir', default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/batch-1/test/store_dir")
parser.add_argument('--saved_vid_root', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_virtual/data/batch-1/')
parser.add_argument('--log_path', default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/batch-1/test/log/test.log', help="日志地址")
parser.add_argument("--ray_log_dir", type=str, default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_virtual/log/ray_log/batch-1/log/ray_log_nice/")
parser.add_argument('--human_voice_path',  type=str, default='/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/batch-1/test/human_voice_path',  help='path of segmented and enhanced audio record')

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
parser.add_argument('--max_offset',  type=int, default=5,  help='Max Video-Audio offset')
parser.add_argument('--min_offset',  type=int, default=-5,  help='Min Video-Audio offset')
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
#         csv_path = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_teethandmouth/data/batch-1/test.csv"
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
        samples = ray.data.read_csv(opt.input_csv_path)
        predictions = samples.map_batches(
            Worker,
            num_gpus=0.5,
            batch_size=1,
            concurrency=16,
        )
        predictions.write_csv(opt.ray_log_dir)