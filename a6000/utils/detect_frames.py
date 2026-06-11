import logging
import sys

import torch 
sys.path.insert(0, "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/")
from my_scenedetect import detect, ContentDetector, split_video_ffmpeg, detect_time
sys.path.append("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/transnetv2")
import cv2
import numpy as np
from my_scenedetect import VideoManager, SceneManager
from my_scenedetect.detectors import ContentDetector
from transnetv2_pytorch import TransNetV2


def detect_scenes(video_path, threshold=30.0):
    """
    :param threshold: 检测阈值，默认为 15.0
    """
    scene_list,fps = detect(video_path, ContentDetector(threshold=threshold))

    if not scene_list: 
        import cv2
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return [(0, total_frames - 1)],fps
    if scene_list:
        # 修正最后一帧
        last_scene_end = scene_list[-1][1].get_frames()
        import cv2
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if last_scene_end < total_frames - 1:
            scene_list[-1] = (scene_list[-1][0], Frame(total_frames - 1))
    frame_list = [(scene[0].get_frames(), scene[1].get_frames()) for scene in scene_list]

    time_list_last = frame2time(frame_list)
    # logging.error(f"{time_list_last},for______{video_path}")

    return frame_list,fps

def compare_scene_detection(video_path, time_list=None, threshold=20.0):
    result_global = detect_scenes(video_path, threshold=threshold)
    if time_list:
        result_time_based = detect_scenes_based_time(video_path, time_list, threshold=threshold)
    else:
        result_time_based = result_global  # 如果没有时间段，则直接使用全局检测结果

    # 打印结果
    for start, end in result_global:
        logging.info(f"开始帧: {start}, 结束帧: {end}")
    logging.info("\n基于时间段的检测结果:")
    for start, end in result_time_based:
        logging.info(f"开始帧: {start}, 结束帧: {end}")
    # 比较结果
    if result_global == result_time_based:
        logging.info("\n两种检测方式的结果一致！")
    else:
        logging.info("\n两种检测方式的结果不一致！")
        logging.info("\n差异分析:")
        global_set = set(result_global)
        time_based_set = set(result_time_based)
        logging.info(f"仅在全局检测中存在的断点: {global_set - time_based_set}")
        logging.info(f"仅在时间段检测中存在的断点: {time_based_set - global_set}")

    return result_global

def detect_scenes_based_time(video_path, time_list, threshold=20.0):
    
    scene_list,fps = detect_time(video_path,time_list, ContentDetector(threshold=threshold),start_in_scene=True)
    if not scene_list:  # 如果没有检测到场景
        import cv2
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return [(0, total_frames - 1)],fps
    frame_list = [(scene[0].get_frames(), scene[1].get_frames()) for scene in scene_list]
    # time_list_last = frame2time(frame_list)
    # logging.error(f"{time_list_last},fuck______,{video_path},{time_list}")
    return frame_list,fps

def frame2time(frame_list,fps=25):
    time_list = [(start / fps, end / fps) for start, end in frame_list]
    return time_list

def split_scenes(video_path, scene_list, output_path):
    """
    使用 PySceneDetect 分割场景并保存。
    :param video_path: 输入视频路径
    :param scene_list: 场景列表
    :param output_path: 分割后视频的保存路径
    """
    split_video_ffmpeg(video_path, scene_list, output_file_template=output_path)


def enhanced_detect_scenes(
    video_path,
    threshold: float = 20.0,
    min_scene_len: int = 15,
    blur_kernel=(5,5),
    merge_short: int = 30
):
    
    scene_list, fps = detect(video_path, ContentDetector(threshold=threshold))

    frame_list = [(start.get_frames(), end.get_frames())
                  for start, end in scene_list]

    if not frame_list:
        import cv2
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return [(0, total-1)], fps

    merged = []
    for s, e in frame_list:
        if merged and (e - s) < merge_short:
            prev_s, prev_e = merged[-1]
            merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))

    return merged, fps


def hybrid_detect_scenes(video_path,
                         psi_threshold=20.0,
                         trans_threshold=0.5,
                         merge_range=5,
                         **psi_kwargs):
    
    frame_list,fps = enhanced_detect_scenes(video_path,29)
    coarse_cuts = [end for (_, end) in frame_list]
    print(coarse_cuts, "coarse_cuts")

    # 2) 读取视频所有帧并预处理到 27×48 RGB uint8
    resize=(27, 48)
    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        small = cv2.resize(rgb, (resize[1], resize[0]))
        frames.append(small)
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames in {video_path}")

    arr = np.stack(frames, axis=0)[None, ...]  # shape (1, T, H, W, 3)
    inp = torch.from_numpy(arr).to(torch.uint8).cuda()

    model = TransNetV2()
    state = torch.load("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/transnetv2/transnetv2-pytorch-weights.pth")
    model.load_state_dict(state)
    model.eval().cuda()

    with torch.no_grad():
        single_pred, all_pred = model(inp)  
        probs = torch.sigmoid(all_pred["many_hot"]).cpu().numpy()[0]

    trans_cuts = list(np.where(probs > trans_threshold)[0])

    print(trans_cuts,"trans_cutstrans_cutstrans_cutstrans_cuts")

    all_cuts = sorted(set(coarse_cuts + trans_cuts))
    clusters = []
    for f in all_cuts:
        if not clusters or f - clusters[-1][-1] > merge_range:
            clusters.append([f])
        else:
            clusters[-1].append(f)
    final_cuts = [int(np.mean(c)) for c in clusters]

    total = len(frames)
    boundaries = [0] + final_cuts + [total - 1]
    scenes = [(boundaries[i], boundaries[i+1]) for i in range(len(boundaries)-1)]
    return scenes,fps

if __name__ == "__main__":
    video = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/test_data/RGZC-01_00-02min.mp4"
    scenes,fps = hybrid_detect_scenes(
        video,
        psi_threshold=22.0,
        min_scene_len=12,
        downscale_factor=2,
        blur_kernel=(5,5),
        merge_short=25,
        trans_threshold=0.296,
        merge_range=8
    )
    print(scenes,f"Detected scenes : {scenes}")
    for s,e in scenes:
        print(f"  {s} → {e}  ({(e-s)/fps:.1f}s)")
