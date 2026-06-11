# import csv
# import os
# import subprocess
# import ray
#
# @ray.remote(memory=8 * 1000 * 1024 * 1024)  # 8G
# def trim_videos(input_path, output_dir, trim_seconds=2):
#     os.makedirs(output_dir, exist_ok=True)
#     # 遍历输入目录中的所有视频文件
#     if input_path.endswith(".mp4"):
#         # print(input_path,"32321")
#         # output_filename = os.path.splitext(file)[0] + "_trimmed.mp4"
#         output_filename = input_path.split("/")[-1].split(".")[0] + "_trimmed.mp4"
#         output_filename = os.path.join(output_dir, output_filename)
#         # print(output_filename,"Saddsa")
#         output_path = os.path.join(output_dir, output_filename)
#
#         ffmpeg_cmd = [
#             "ffmpeg",
#             "-ss", str(trim_seconds),
#             "-i", input_path,
#             "-c:v", "libx264",
#             "-c:a", "aac",
#             "-crf", "10",
#             output_path
#         ]
#
#         try:
#             subprocess.run(ffmpeg_cmd, check=True)
#         except subprocess.CalledProcessError as e:
#             pass
#
# if __name__ == "__main__":
#     result_refs = []
#     # input_directory = "test/scenes_face_subtitles_detection/talking/youtube_last_12.9/videos_noST"
#     input_csv_path = "../test/input/cut_vid_2s.csv"
#     input_path = list(csv.DictReader(open(input_csv_path, "r", encoding="utf-8-sig")))
#     output_directory = "test/scenes_face_subtitles_detection/talking/youtube_last_12.9/cut_vid_music_2s"
#     trim_seconds = 2
#
#     for item in input_path:
#         input_path = item["oss_url"]
#         # trim_videos(input_path, output_directory, trim_seconds)
#         result_refs.append(trim_videos.remote(input_path, output_directory, trim_seconds))
#
#     results = ray.get(result_refs)

import csv
import os
import argparse
import subprocess
import ray


def process(vid_url, output_folder, trim_seconds=2):
    vid_name = os.path.basename(vid_url)
    up_name = os.path.dirname(vid_url).split('/')[-1]
    os.makedirs(os.path.join(output_folder, up_name), exist_ok=True)
    output_file = os.path.join(output_folder, up_name, vid_name)
    print(output_file, "output_fileoutput_fileoutput_fileoutput_file")

    # command = [
    #     'ffmpeg',
    #     '-i', vid_url,
    #     '-vf', f"fps={25}",
    #     '-c:v', 'libx264',
    #     '-c:a', 'copy',
    #     '-crf', '10',
    #     '-preset', 'veryfast',
    #     output_file
    # ]

    # ffmpeg_cmd = [
    #                 "ffmpeg",
    #                 "-ss", str(trim_seconds),
    #                 "-i", vid_url,
    #                 "-c:v", "libx264",
    #                 "-c:a", "aac",
    #                 "-crf", "10",
    #                 output_file
    #             ]
    command = f"ffmpeg -ss {str(trim_seconds)} -i {vid_url} -c:v libx264 -c:a aac -crf 10 -preset veryfas {output_file}"

    # command = f"ffmpeg -i {vid_url} -vf fps=25 -c:v libx264 -c:a copy -crf 10 -preset veryfast {output_file}"
    os.system(command)

    # try:
    #     subprocess.run(ffmpeg_cmd, check=True)
    # except subprocess.CalledProcessError as e:
    #     pass


parser = argparse.ArgumentParser()
parser.add_argument('--store_dir', default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/test/cut_vid_2s")
parser.add_argument('--is_local', default=False)

args = parser.parse_args()


class Worker:
    def __init__(self):
        pass

    def __call__(self, item):
        if args.is_local:
            vid_path = item['oss_url']
        else:
            vid_path = item['oss_url'][0]

        try:
            process(vid_path, args.store_dir)
            item['status'] = [1]
        except Exception as e:
            print(f"!!!!!!!!! Error process {vid_path}")
            print('Reason:', e)
            item['status'] = [0]
        return item


csv_file_path = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/test/input/cut_vid_2s.csv"
if args.is_local:
    samples = list(csv.DictReader(open(csv_file_path, "r", encoding="utf-8-sig")))

    worker = Worker()
    for item in samples:
        worker(item)

else:
    samples = ray.data.read_csv(csv_file_path)
    predictions = samples.map_batches(
        Worker,
        num_cpus=1,
        batch_size=1,
        concurrency=48,
    )
    predictions.write_csv("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/test/cut_vid_2s/log")
