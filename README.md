# 双人视频处理 Pipeline（源码）

本仓库包含两个核心脚本及其**本地代码依赖**，用于双人对话视频的筛选与处理。

> ⚠️ **模型权重未入库**：权重文件（`.pth/.pt/.ckpt/.onnx` 等）超过 GitHub 单文件 100MB 限制，已通过 `.gitignore` 排除，需自行准备（见下方）。

## 主脚本

- `dataPipeline/openhuman-multiple/pipeline/all-in-one/filter_two_person.py`
  用 GroundingDINO 检测视频是否为「双人」场景（采样帧中 90% 为 2 张人脸）。
- `dataPipeline/openhuman-multiple/pipeline/all-in-one/filter_two_in_one.py`
  完整流程：人声分离(MelBandRoformer) + 语音增强(ClearVoice) + 说话人分割(pyannote)
  + SAM2 人脸 mask 跟踪 + SyncNet 主动说话人验证，输出 mask/landmarks/可视化。

## 目录结构（沿用原 `Data_process` 相对布局）

```
a6000/
  Music-Source-Separation-Training/   # 人声分离 + clearvoice 增强 (utils_separation, clearvoice)
  syncnet_python-master/              # SyncNet (SyncNetInstance, detectors/S3FD)
  utils/                              # detect_body 等
  process_for_tvshow/                # pipeline/utils
  ckps/                              # 配置文件 (权重已排除; 含 syncnet_v2.model 52MB)
dataPipeline/
  third_part/Grounded_SAM2_opt/      # GroundingDINO + SAM2 (sam2_opt/sam2/sam2)
  openhuman-multiple/pipeline/all-in-one/   # 两个主脚本
```

> 已剔除 `a6000/mmpose-main`（脚本中 `detect_mouth_keypoint` 用到，但主流程未调用）。

## 需要自备的模型权重

脚本中默认从 `/mnt/cfs/shanhai/lihaoran/Data_process/...` 读取，请按需放置或修改路径：

| 权重 | 脚本中的路径 |
|---|---|
| GroundingDINO | `a6000/ckps/groundingdino_swint_ogc.pth` |
| SAM2 | `dataPipeline/third_part/Grounded_SAM2_opt/checkpoints/sam2.1_hiera_large.pt` |
| MelBandRoformer | `a6000/Music-Source-Separation-Training/ckpts/MelBandRoformer.ckpt` |
| ClearVoice (MossFormer2_SE_48K) | 由 `clearvoice` 自动加载 |
| pyannote speaker-diarization-3.1 | 通过 `HF_TOKEN` 在线/本地加载 |

## 运行前注意

- 脚本里的 `sys.path` 与权重路径**硬编码为** `/mnt/cfs/shanhai/lihaoran/Data_process/...`，
  在新环境需改成本仓库实际所在路径，或把仓库放到对应目录结构下。
- 依赖第三方包（pip 环境，非本仓库）：`torch`、`ray`、`accelerate`、`decord`、
  `supervision`、`pyannote.audio`、`librosa`、`soundfile`、`ffmpeg-python`、`moviepy`、
  `pydub`、`easyocr`、`rtmlib`、`pycocotools` 等。
