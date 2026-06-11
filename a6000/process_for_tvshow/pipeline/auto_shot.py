import os
import sys
sys.path.append("/home/ubuntu/MyFiles/haoran/code/Data_process_talking")
sys.path.append("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/TransNetV2-master/inference")

import pickle
import numpy as np
from utils import mAP_f1_p_fix_r
from utils import evaluate_scenes, predictions_to_scenes
from utils import get_frames, get_batches, scenes2zero_one_representation, visualize_predictions
import ffmpeg
import os
import pickle
import numpy as np
import torch
# from transnetv2 import TransNetV2
### install and configure transnetv2 pretrained model https://github.com/soCzech/TransNetV2/tree/master/inference


if __name__ == "__main__":

    video_path = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/test_data/RGZC-01_01-02min.mp4"

    fnm = os.path.basename(video_path)[:-4]
    fnm_path_dict = { fnm: video_path }

    with open('/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/pipeline/AutoShot-main/gt_scenes_dict_baseline_v2.pickle', 'rb') as handle:
        gt_scenes_dict = pickle.load(handle)
    handle.close()
    
    print(sum( [len(annot) for _, annot in gt_scenes_dict.items()]))

    with open('/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/pipeline/AutoShot-main/baseline_one_hot_pred_dict_baseline.pickle', 'rb') as handle:
        baseline_one_hot_pred_dict = pickle.load(handle)
    handle.close()
    
    print(gt_scenes_dict["20915607770"])

    mAP, metric_F1, precision, recall, threshold, miou = mAP_f1_p_fix_r(baseline_one_hot_pred_dict, gt_scenes_dict)
    print("Baseline 0.5", metric_F1, precision, recall, threshold)

    with open('/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/pipeline/AutoShot-main/supernet_best_f1.pickle', 'rb') as handle:
        supernet_best_f1_one_hot_pred_dict = pickle.load(handle)
    handle.close()

    mAP, metric_F1, precision, recall, threshold, miou = mAP_f1_p_fix_r(supernet_best_f1_one_hot_pred_dict, gt_scenes_dict, fixed_r=-1)
    print("supernet_best_f1", metric_F1, precision, recall, threshold)
#     supernet_best_f1 0.8405448717948718 0.8473344103392568 0.8338632750397457 0.296

    print(fnm_path_dict,"fnm_path_dictfnm_path_dict")

    fnm = list(fnm_path_dict.keys())[0]
    if fnm not in gt_scenes_dict:
    # 如果你没有这条的 GT，就得自己手写一个空场景数组
        gt_scenes_dict = {fnm: np.array([], dtype=int)}
    else:
        gt_scenes_dict = {fnm: gt_scenes_dict[fnm]}

    baseline_one_hot_pred_dict = {fnm: baseline_one_hot_pred_dict[fnm]}
    supernet_best_f1_one_hot_pred_dict = {fnm: supernet_best_f1_one_hot_pred_dict[fnm]}

    frames = get_frames(fnm_path_dict[fnm])
    img = visualize_predictions(
        frames,
        predictions    = scenes2zero_one_representation(gt_scenes_dict[fnm], frames.shape[0]),
        predictions_2  = baseline_one_hot_pred_dict[fnm],
        predictions_3  = (supernet_best_f1_one_hot_pred_dict[fnm] > threshold).astype(np.uint8),
        show_frame_num = True
    )
    os.makedirs("./im_video_annotation_supernet_best_f1/", exist_ok=True)
    img.save(f"./im_video_annotation_supernet_best_f1/{fnm}.png")


    # for fnm, annot in gt_scenes_dict.items():
    #     print(fnm,"fnmfnmfnm")
    #     frames = get_frames(fnm_path_dict[fnm])
    #     img = visualize_predictions(
    #         frames,
    #         predictions=scenes2zero_one_representation(annot.astype(np.int), frames.shape[0]),
    #         predictions_2=baseline_one_hot_pred_dict[fnm],
    #         predictions_3=(supernet_best_f1_one_hot_pred_dict[fnm]>0.296).astype(np.uint8),
    #         show_frame_num=True
    #     )
    #     if not os.path.exists("./im_video_annotation_supernet_best_f1/"):
    #         os.mkdir("./im_video_annotation_supernet_best_f1/")
    #     im = img.save("./im_video_annotation_supernet_best_f1/" + fnm + ".png")