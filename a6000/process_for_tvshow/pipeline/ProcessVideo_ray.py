import copy
import glob

from scipy import signal
from detectors import S3FD
import cv2
from decord import VideoReader
from scenedetect import VideoManager, SceneManager
from scenedetect.stats_manager import StatsManager
from scenedetect.detectors import ContentDetector
import os
import numpy as np
from scipy.interpolate import interp1d
import soundfile as sf
from scipy.io import wavfile
import pandas as pd

def inference_faces(DET, frames):
    dets = []
    for fidx, frame in enumerate(frames):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        bboxes = DET.detect_faces(frame_rgb, conf_th=0.9, scales=[0.2])
        dets.append([{
            'frame': fidx,
            'bbox': bbox[:-1].tolist(),
            'conf': bbox[-1]
        } for bbox in bboxes])
    return dets

def convert_to_avi(opt, video_path):
    """Convert video to AVI format for scene detection"""
    os.makedirs(opt.temp_dir, exist_ok=True)
    output_path = os.path.join(opt.temp_dir, os.path.basename(video_path).split(".")[0] + ".avi")
    try:
        os.system(f'ffmpeg -i {video_path} -c:v mjpeg {output_path}')
        return output_path
    except Exception as e:
        print(f"Error converting video to AVI: {str(e)}")
        return None

def cleanup_temp_dir(opt):
    """Clean up temporary directory"""
    try:
        for file in os.listdir(opt.temp_dir):
            file_path = os.path.join(opt.temp_dir, file)
            if os.path.isfile(file_path):
                os.unlink(file_path)
    except Exception as e:
        print(f"Error cleaning up temp directory: {str(e)}")

def scene_detection(avi_path, content_detector):
    """Detect scenes in video using PySceneDetect"""
    try:
        video_manager = VideoManager([avi_path])
        stats_manager = StatsManager()
        scene_manager = SceneManager(stats_manager)
        scene_manager.add_detector(content_detector)
        
        base_timecode = video_manager.get_base_timecode()
        video_manager.set_downscale_factor()
        video_manager.start()
        
        scene_manager.detect_scenes(frame_source=video_manager)
        scene_list = scene_manager.get_scene_list(base_timecode)
        
        if scene_list == []:
            scene_list = [(video_manager.get_base_timecode(), video_manager.get_current_timecode())]
        
        print(f'{avi_path} - scenes detected {len(scene_list)}')
        return scene_list
        
    except Exception as e:
        print(f"Error in scene detection: {str(e)}")
        return []
    
def bb_intersection_over_union(boxA, boxB):
  
  xA = max(boxA[0], boxB[0])
  yA = max(boxA[1], boxB[1])
  xB = min(boxA[2], boxB[2])
  yB = min(boxA[3], boxB[3])
 
  interArea = max(0, xB - xA) * max(0, yB - yA)
 
  boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
  boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
 
  iou = interArea / float(boxAArea + boxBArea - interArea)
 
  return iou

def track_shot(opt, scenefaces):
  
  scenefaces = copy.deepcopy(scenefaces)
  iouThres  = 0.5     # Minimum IOU between consecutive face detections
  tracks    = []
  
  while True:
    track     = []
    for framefaces in scenefaces:
      for face in framefaces:
        if track == []:
          track.append(face)
          framefaces.remove(face)
        elif face['frame'] - track[-1]['frame'] <= opt.num_failed_det:
          iou = bb_intersection_over_union(face['bbox'], track[-1]['bbox'])
          if iou > iouThres:
            track.append(face)
            framefaces.remove(face)
            continue
        else:
          break

    if track == []:
      break
    elif len(track) > opt.min_track:
      
      framenum    = np.array([ f['frame'] for f in track ])
      bboxes      = np.array([np.array(f['bbox']) for f in track])

      frame_i   = np.arange(framenum[0],framenum[-1]+1)

      bboxes_i    = []
      for ij in range(0,4):
        interpfn  = interp1d(framenum, bboxes[:,ij])
        bboxes_i.append(interpfn(frame_i))
      bboxes_i  = np.stack(bboxes_i, axis=1)

      if max(np.mean(bboxes_i[:,2]-bboxes_i[:,0]), np.mean(bboxes_i[:,3]-bboxes_i[:,1])) > opt.min_face_size:
        tracks.append({'frame':frame_i,'bbox':bboxes_i})

  return tracks

def crop_video_fan(opt, track, frames, start_frame=None, end_frame=None):
    cropped = []
    for fidx, bbox in track:
        if start_frame is not None and fidx < start_frame: continue
        if end_frame   is not None and fidx > end_frame:   continue
        if fidx < 0 or fidx >= len(frames):                continue
        frame = frames[fidx]
        # …（原来的 padding + crop + resize 逻辑）…
        cropped.append(face_resized)
    return np.array(cropped)


def crop_video_fan_based_time(track, frames, frame_idxs):
    cropped_frames = []

    for frame_idx, bbox in track:
        if frame_idx not in frame_idxs:
            continue
        if frame_idx < 0 or frame_idx >= len(frames):
            continue

    # for frame_idx, bbox in track:
    #     if start_frame is not None and end_frame is not None:
    #         if frame_idx <= start_frame or frame_idx > end_frame:
    #             continue
    #     if frame_idx < 0 or frame_idx >= len(frames):
    #         continue

        frame = frames[frame_idx]
        cs = 0.40
        bs = max((bbox[3] - bbox[1]), (bbox[2] - bbox[0])) / 2
        bsi = int(bs * (1 + 2 * cs))

        padded = np.pad(frame, ((bsi, bsi), (bsi, bsi), (0, 0)),
                        'constant', constant_values=110)

        my = (bbox[1] + bbox[3]) / 2 + bsi
        mx = (bbox[0] + bbox[2]) / 2 + bsi
        face = padded[
            int(my - bs):int(my + bs * (1 + 2 * cs)),
            int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))
        ]

        if face.size == 0:
            print(f"Warning: Empty crop for frame {frame_idx}, skipping.")
            continue
        try:
            face_resized = cv2.resize(face, (224, 224))
        except Exception as e:
            print(f"Error resizing frame {frame_idx}: {e}")
            continue

        cropped_frames.append(face_resized)

    return np.array(cropped_frames)


def crop_video_fan(opt, track, frames):
    """Crop faces from frames array based on track information"""
    cropped_frames = []
    # for frame_idx, bbox in zip(track):
    #     if frame_idx >= len(frames):
    #         continue
    for frame_idx, bbox in track:
        if frame_idx >= len(frames):
            continue
        frame = frames[frame_idx]
        cs = opt.crop_scale
        bs = max((bbox[3] - bbox[1]), (bbox[2] - bbox[0])) / 2
        bsi = int(bs * (1 + 2 * cs))

        padded = np.pad(frame, ((bsi, bsi), (bsi, bsi), (0, 0)), 
                      'constant', constant_values=110)

        # Crop face region
        my = (bbox[1] + bbox[3])/2 + bsi
        mx = (bbox[0] + bbox[2])/2 + bsi
        face = padded[int(my - bs):int(my + bs * (1 + 2 * cs)),int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]

        if face.size == 0:
            print(f"Warning: Empty crop for frame {frame_idx} with bbox {bbox}, skipping.")
            continue

        try:
            face_resized = cv2.resize(face, (224, 224))
        except Exception as e:
            print(f"Error resizing face for frame {frame_idx}: {e}")
            continue

        cropped_frames.append(face_resized)

    return np.array(cropped_frames)

def crop_video_for_track(opt, track, frames):
    # 用于保存每帧检测框的中心及半边长
    dets = {'x': [], 'y': [], 's': []}
    for det in track:
        # 将 det 转为一维数组，确保形状为 (4,)
        det = np.array(det).flatten()
        if det.size < 4:
            print("Warning: bbox size < 4, skipping:", det)
            continue
        # 使用左右、上下宽度中较大值的一半作为尺度
        dets['s'].append(max((det[3] - det[1]), (det[2] - det[0])) / 2)
        dets['y'].append((det[1] + det[3]) / 2)
        dets['x'].append((det[0] + det[2]) / 2)
    
    # 对检测数据进行中值滤波平滑
    dets['s'] = signal.medfilt(dets['s'], kernel_size=13)
    dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
    dets['y'] = signal.medfilt(dets['y'], kernel_size=13)
    
    cropped_frames = []
    # 使用 opt.crop_scale（如果 opt 中有此属性）
    cs = opt.crop_scale  if hasattr(opt, 'crop_scale') else 0.4
    for fidx, frame_idx in enumerate(track['frame']):
        # 检测框半边长
        bs = dets['s'][fidx]
        # Padding大小，根据 crop_scale 扩展
        bsi = int(bs * (1 + 2 * cs))
        
        # 防止帧索引越界
        if frame_idx >= len(frames):
            continue
        image = frames[frame_idx]
        if image is None:
            continue
        
        # 对图像进行 padding，避免裁剪区域超出边界
        padded = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)),
                        mode='constant', constant_values=(110, 110))
        # 计算裁剪区域中心（加上 padding 偏移）
        my = dets['y'][fidx] + bsi
        mx = dets['x'][fidx] + bsi
        # 裁剪区域范围计算（可根据实际情况微调）
        y1 = int(my - bs)
        y2 = int(my + bs * (1 + 2 * cs))
        x1 = int(mx - bs * (1 + cs))
        x2 = int(mx + bs * (1 + cs))
        face = padded[y1:y2, x1:x2]
        # 如果裁剪区域为空，则跳过
        if face.size == 0 or face.shape[0] == 0 or face.shape[1] == 0:
            print(f"Warning: Empty crop at frame index {frame_idx}, skipping.")
            continue
        try:
            face_resized = cv2.resize(face, (224, 224))
        except cv2.error as e:
            print(f"cv2.resize error at frame index {frame_idx}: {e}")
            continue
        cropped_frames.append(face_resized)

    # 如果帧数不足，可以选择补充（例如复制最后一帧）以满足后续需求
    min_frames = 5
    if len(cropped_frames) > 0 and len(cropped_frames) < min_frames:
        while len(cropped_frames) < min_frames:
            cropped_frames.append(cropped_frames[-1].copy())

    return cropped_frames
    

import os
import cv2
import numpy as np
from scipy import signal

def crop_video(opt, track, frames):
    dets = {'x': [], 'y': [], 's': []}
    for det in track['bbox']:
        # 将 det 转为一维数组，确保形状为 (4,)
        det = np.array(det).flatten()
        if det.size < 4:
            print("Warning: bbox size < 4, skipping:", det)
            continue
        # 取左右、上下宽度的最大值的一半作为尺度
        dets['s'].append(max((det[3] - det[1]), (det[2] - det[0])) / 2)
        dets['y'].append((det[1] + det[3]) / 2)  # 垂直中心
        dets['x'].append((det[0] + det[2]) / 2)  # 水平中心

    # 对检测数据进行中值滤波平滑
    dets['s'] = signal.medfilt(dets['s'], kernel_size=13)
    dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
    dets['y'] = signal.medfilt(dets['y'], kernel_size=13)

    cropped_frames = []
    for fidx, frame_idx in enumerate(track['frame']):
        cs = 0.40
        bs = dets['s'][fidx]   # 检测框半边长
        bsi = int(bs * (1 + 2 * cs))  # Padding 大小

        # 防止帧索引越界
        if frame_idx >= len(frames):
            continue

        image = frames[frame_idx]
        if image is None:
            continue

        # 对图像进行 padding，保证裁剪区域不会超出边界
        padded = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)),
                        mode='constant', constant_values=(110, 110))
        # 计算裁剪区域中心（加上 padding 的偏移）
        my = dets['y'][fidx] + bsi
        mx = dets['x'][fidx] + bsi
        # 裁剪出人脸区域（区域范围根据检测框和 crop_scale 调整）
        y1 = int(my - bs)
        y2 = int(my + bs * (1 + 2 * cs))
        x1 = int(mx - bs * (1 + cs))
        x2 = int(mx + bs * (1 + cs))
        face = padded[y1:y2, x1:x2]

        # 检查裁剪区域是否为空或尺寸异常
        if face.size == 0 or face.shape[0] == 0 or face.shape[1] == 0:
            print(f"Warning: Empty crop at frame index {frame_idx}, skipping.")
            continue

        try:
            face_resized = cv2.resize(face, (224, 224))
        except cv2.error as e:
            print(f"cv2.resize error at frame index {frame_idx}: {e}")
            continue

        cropped_frames.append(face_resized)

    # 返回结果：保留原始 track 信息和处理后的检测数据，同时返回裁剪后的帧序列
    return {'track': track, 'proc_track': dets, 'cropped_frames': np.array(cropped_frames)}










# def crop_video(frames, track, opt):
#     """Crop faces from frames array based on track information"""
#     import numpy as np
#     import cv2
#     from scipy import signal

#     cropped_frames = []
#     for fidx, frame_idx in enumerate(track['frame']):
#         # 取当前帧对应的 bbox，并转换为一维数组
#         bbox = np.array(track['bbox'][fidx]).flatten()
#         if bbox.size < 4:
#             print(f"Warning: Invalid bbox at frame index {frame_idx}: {bbox}, skipping.")
#             continue

#         cs = opt.crop_scale
#         # 计算检测框的半边长：取左右和上下的宽度中较大的那一个的一半
#         bs = max((bbox[3] - bbox[1]), (bbox[2] - bbox[0])) / 2
#         bsi = int(bs * (1 + 2 * cs))  # 计算 padding 大小

#         # 防止帧索引越界
#         if frame_idx >= len(frames):
#             continue

#         image = frames[frame_idx]
#         if image is None:
#             continue

#         # 对图像进行 padding
#         padded = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)),
#                         mode='constant', constant_values=(110, 110))
#         # 计算裁剪区域中心（加上 padding 的偏移）
#         my = (bbox[1] + bbox[3]) / 2 + bsi
#         mx = (bbox[0] + bbox[2]) / 2 + bsi
#         # 裁剪出人脸区域
#         y1 = int(my - bs)
#         y2 = int(my + bs * (1 + 2 * cs))
#         x1 = int(mx - bs * (1 + cs))
#         x2 = int(mx + bs * (1 + cs))
#         face = padded[y1:y2, x1:x2]

#         # 检查裁剪区域是否为空
#         if face.size == 0 or face.shape[0] == 0 or face.shape[1] == 0:
#             print(f"Warning: Empty crop at frame index {frame_idx}, skipping.")
#             continue

#         try:
#             face_resized = cv2.resize(face, (224, 224))
#         except cv2.error as e:
#             print(f"cv2.resize error at frame index {frame_idx}: {e}")
#             continue

#         cropped_frames.append(face_resized)

#     return np.array(cropped_frames)



# def crop_video_in_memory(opt, track):
#     """
#     根据 track 信息对图像进行裁剪，返回裁剪后的人脸图像序列（不保存结果）。
    
#     参数：
#       opt: 包含参数，例如 frames_dir、reference、crop_scale、frame_rate 等
#       track: 字典，包含以下键：
#              'frame': 列表，记录每个裁剪帧在原视频中的帧索引
#              'bbox': 数组，记录每帧对应的边框坐标 [x1, y1, x2, y2]
    
#     返回：
#       cropped_frames: 裁剪后的人脸图像列表，每个元素大小为 (224, 224, 3)
#     """
#     # 读取所有帧文件路径（假设已经存放为 jpg 格式）
#     flist = glob.glob(os.path.join(opt.frames_dir, opt.reference, '*.jpg'))
#     flist.sort()

#     # 计算每一帧裁剪区域的中心和半边长（用于确定裁剪区域）
#     dets = {'x': [], 'y': [], 's': []}
#     for det in track['bbox']:
#         # 取左右、上下宽度的最大值的一半作为尺度
#         dets['s'].append(max((det[3] - det[1]), (det[2] - det[0])) / 2)
#         dets['y'].append((det[1] + det[3]) / 2)  # 垂直中心
#         dets['x'].append((det[0] + det[2]) / 2)  # 水平中心

#     # 对检测数据进行中值滤波平滑
#     dets['s'] = signal.medfilt(dets['s'], kernel_size=13)
#     dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
#     dets['y'] = signal.medfilt(dets['y'], kernel_size=13)

#     cropped_frames = []
#     for fidx, frame_idx in enumerate(track['frame']):
#         cs = opt.crop_scale
#         bs = dets['s'][fidx]  # 检测框半边长
#         bsi = int(bs * (1 + 2 * cs))  # Padding 大小

#         # 防止帧索引越界
#         if frame_idx >= len(flist):
#             continue

#         image = cv2.imread(flist[frame_idx])
#         if image is None:
#             continue

#         # 对图像进行 Padding
#         padded = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)),
#                         'constant', constant_values=(110, 110))
#         # 计算裁剪区域中心（加上 padding 偏移）
#         my = dets['y'][fidx] + bsi
#         mx = dets['x'][fidx] + bsi
#         # 裁剪出人脸区域（范围根据检测框和 crop_scale 调整）
#         face = padded[int(my - bs):int(my + bs * (1 + 2 * cs)),
#                       int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]
#         # 将裁剪区域调整到固定大小
#         face_resized = cv2.resize(face, (224, 224))
#         cropped_frames.append(face_resized)

#     # 返回裁剪后的人脸图像列表
#     return np.array(cropped_frames)

# def crop_video_in_memory(opt, track, frames):
#     dets = {'x': [], 'y': [], 's': []}
#     for det in track['bbox']:
#         # 取左右、上下宽度的最大值的一半作为尺度
#         dets['s'].append(max((det[3] - det[1]), (det[2] - det[0])) / 2)
#         dets['y'].append((det[1] + det[3]) / 2)  # 垂直中心
#         dets['x'].append((det[0] + det[2]) / 2)  # 水平中心

#     # 对检测数据进行中值滤波平滑
#     dets['s'] = signal.medfilt(dets['s'], kernel_size=13)
#     dets['x'] = signal.medfilt(dets['x'], kernel_size=13)
#     dets['y'] = signal.medfilt(dets['y'], kernel_size=13)

#     cropped_frames = []
#     for fidx, frame_idx in enumerate(track['frame']):
#         cs = opt.crop_scale
#         bs = dets['s'][fidx]  # 检测框半边长
#         bsi = int(bs * (1 + 2 * cs))  # 计算 padding 大小

#         # 防止帧索引越界
#         if frame_idx >= len(frames):
#             continue

#         image = frames[frame_idx]
#         if image is None:
#             continue

#         # 对图像进行 padding，避免裁剪区域超出边界
#         padded = np.pad(image, ((bsi, bsi), (bsi, bsi), (0, 0)),
#                         mode='constant', constant_values=(110, 110))
#         # 计算裁剪区域中心（加上 padding 的偏移）
#         my = dets['y'][fidx] + bsi
#         mx = dets['x'][fidx] + bsi
#         # 裁剪出人脸区域，范围根据检测框和 crop_scale 调整
#         face = padded[int(my - bs):int(my + bs * (1 + 2 * cs)),
#                       int(mx - bs * (1 + cs)):int(mx + bs * (1 + cs))]

#         # 检查裁剪区域是否为空或尺寸异常
#         if face.size == 0 or face.shape[0] == 0 or face.shape[1] == 0:
#             print(f"Warning: Empty crop at frame index {frame_idx}, skipping.")
#             continue

#         try:
#             face_resized = cv2.resize(face, (224, 224))
#         except cv2.error as e:
#             print(f"cv2.resize error at frame index {frame_idx}: {e}")
#             continue

#         # face_resized = cv2.resize(face, (224, 224))
#         cropped_frames.append(face_resized)

#     return np.array(cropped_frames)


# def extract_track_audio(audio_data, track, frame_rate):
#     """Extract audio segment for a specific face track"""
#     if audio_data is None:
#         return None
#     sample_rate = 16000
#     # Calculate time indices from frames
#     audiostart = (track['frame'][0]) / frame_rate
#     audioend = (track['frame'][-1] + 1) / frame_rate

#     # Convert to sample indices and select the segment
#     start_sample = int(audiostart * sample_rate)
#     end_sample = int(audioend * sample_rate)
#     selected_audio = audio_data[start_sample:end_sample]
    # return selected_audio

def extract_track_audio(audio_data, track, frame_rate):
    """Extract audio segment for a specific face track"""
    if audio_data is None:
        return None
    sample_rate = 16000

    audiostart = (track[0][0]) / frame_rate  
    audioend = (track[-1][0] + 1) / frame_rate 

    # Convert to sample indices and select the segment
    start_sample = int(audiostart * sample_rate)
    end_sample = int(audioend * sample_rate)
    selected_audio = audio_data[start_sample:end_sample]
    return selected_audio

def extract_audio_by_time(audio_data, sample_rate, start_frame, end_frame):
    start_sample = int(round(start_frame * sample_rate / 25))
    end_sample   = int(round(end_frame   * sample_rate / 25))
    return audio_data[start_sample:end_sample]

def extract_audio_by_track(audio_data,frame_idx,fps=25,sample_rate=16000):
    snippets = []
    for fidx in frame_idx:
        t0 = fidx / fps
        t1 = (fidx + 1) / fps
        s0 = int(round(t0 * sample_rate))
        s1 = int(round(t1 * sample_rate))
        snippets.append(audio_data[s0:s1])
    if snippets:
        return np.concatenate(snippets)
    else:
        return np.zeros(0, dtype=audio_data.dtype)


def extract_track_audio(audio_data, track, frame_rate, sample_rate=16000):
    audiostart = track[0]  # 获取音频段的起始时间（以秒为单位）
    audioend = track[-1]  # 获取音频段的结束时间（以秒为单位）
    
    # 转换为样本索引
    start_sample = int(audiostart * sample_rate)
    end_sample = int(audioend * sample_rate)
    
    # 从音频数据中提取相应的音频片段
    selected_audio = audio_data[start_sample:end_sample]
    
    return selected_audio

def cleanup_temp_dir(temp_dir):
    """Clean up temporary directory"""
    try:
        for file in os.listdir(temp_dir):
            file_path = os.path.join(temp_dir, file)
            if os.path.isfile(file_path):
                os.unlink(file_path)
    except Exception as e:
        print(f"Error cleaning up temp directory: {str(e)}")
