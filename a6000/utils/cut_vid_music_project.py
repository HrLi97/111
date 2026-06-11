import os
from my_scenedetect.video_splitter import split_video_ffmpeg
from my_scenedetect.frame_timecode import FrameTimecode
import json
import ray

DEFAULT_FFMPEG_ARGS = "-map 0:v:0 -map 0:a? -map 0:s? -c:v libx264 -preset veryfast -crf 10 -c:a aac"


headers = dict()
headers['content-disposition'] = 'inline'

ray.init()

@ray.remote(memory=8 * 1000 * 1024 * 1024)  # 8G
def extract_clips(cut_info, fps, vid_path, save_vid_root):
    if cut_info is None:
        print(f"{vid_path} ----> {input_file['abandonRemark']}")
        return
    # temp_dir = "/home/ubuntu/MyFiles/video_temp"
    vid_name = os.path.basename(vid_path)
    up_id = vid_name.split('-')[0]
    try:
        # tmp_vid_path = f"{temp_dir}/{vid_name}"
        # bucket.get_object_to_file(vid_path, tmp_vid_path)
        # tmp_vid_path = os.path.join("/home/ubuntu/MyFiles/liujie/datasets/datasets_source/pose2vid/bilibili/", up_id, vid_name)
        tmp_vid_path = os.path.join("/home/ubuntu/MyFiles/music_bilibili", up_id, vid_name)
    except Exception as e:
        print(f"oss error, reseaon is {e}, {vid_path} !!!!!!!!!")
        return

    scene_list = []
    for item in cut_info:
        frame_start, frame_end = item["start"], item["end"]

        if frame_start == frame_end:
            print(f"{vid_path} ----> same frames!!!!!!!!!!!!!!!!")
            continue
        else:
            scene_list.append((FrameTimecode(frame_start, fps=fps), FrameTimecode(frame_end, fps=fps)))

    output_template = os.path.join(save_vid_root, up_id, '$VIDEO_NAME-$START_FRAME-$END_FRAME.mp4')

    try:
        split_video_ffmpeg(tmp_vid_path, scene_list, output_file_template=output_template,
                           arg_override=DEFAULT_FFMPEG_ARGS, show_progress=False)
        print(f'succeed {tmp_vid_path}')
    except:
        print(f'failed {tmp_vid_path}')
    # os.remove(tmp_vid_path)


def read_manifest(file_path):
    out_lines = []
    with open(file_path, 'r') as file:
        for line in file.readlines():
            item = json.loads(line)
            out_lines.append(item)
    return out_lines


# Launch all prediction tasks.
# input_files = read_manifest("./pose2vid_bilibili_240806.manifest")
# task_id = "label-1820714431196430336-system"

input_files = read_manifest("/home/ubuntu/MyFiles/projects/VidCut/bilibili_music_0805.manifest")
task_id = "label-1820720655644499968-system"

result_refs = []

save_root_path = "/home/ubuntu/MyFiles/bilibili_music_cut"

for input_file in input_files:
    vid_path = input_file['data']['oss_url']
    orig_vid_path = vid_path.split("?OSSAccessKeyId")[0].replace("http://shanhai-ai.oss-cn-beijing.aliyuncs.com/", "")
    # new_vid_path = bucket.sign_url('GET', orig_vid_path, 36000000, headers=headers, slash_safe=True)

    mark_result = input_file[task_id]['results'][0]['MarkResult']

    if mark_result is not None:
        info = json.loads(input_file[task_id]['results'][0]['MarkResult'])
        fps = info['meta']['fps']

        cut_info = info['annotations']

        result_refs.append(extract_clips.remote(cut_info, fps, orig_vid_path, save_root_path))

        # extract_clips(cut_info, fps, orig_vid_path, save_root_path)
        # print(cut_info)

results = ray.get(result_refs)
