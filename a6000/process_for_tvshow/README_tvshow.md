### version1汇总

/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/
├── README_tvshow.md         # 本文档
├── data                     # 存放数据
├── pipeline/     # 处理逻辑代码
│   ├── 1-cut.py              
│   ├── 2-filter-new.py          
│   └── ...                  # 其它相关辅助脚本和资源

#### 1. pipeline/1-cut.py 将源数据进行场景切分，注意detect_scenes阈值参数，分成2-5s的短视频
#### 2. pipeline/filter-new.py 首先进行ClearVoice音频增强(需要进一步验证效果)保存音频至路径opt.store_dir; VideoReader读取视频，调用调用sam2检测人脸，alltracks存放不同人脸bbox；使用pyannote将音频根据说话人的不同分段，syncnet计算参数判断当前音频说话人
#### 3. 存储格式： audio_path, all_speaker_data, video_path
##### all_speaker_data： start_time，end_time，offset，conf，speaker_id，mask


/`python pipeline/2-filter-new.py \
`