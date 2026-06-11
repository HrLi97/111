# coding: utf-8
__author__ = 'Roman Solovyev (ZFTurbo): https://github.com/ZFTurbo/'

import argparse
import librosa
from tqdm.auto import tqdm
import sys
import os
import torch
import numpy as np
import soundfile as sf
import ray
import csv
import tempfile

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)
from utils import demix, get_model_from_config
from clearvoice.clearvoice import ClearVoice
import warnings
warnings.filterwarnings("ignore")

def run_one(path, model, args, config, device, verbose=False):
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
    if args.use_tta:
        track_proc_list.extend([mix[::-1].copy(), -1. * mix.copy()])

    full_result = []
    for mix in track_proc_list:
        waveforms = demix(config, model, mix, device, pbar=not args.disable_detailed_pbar, model_type=args.model_type)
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

    if args.extract_instrumental:
        instr = 'vocals' if 'vocals' in instruments else instruments[0]
        instruments.append('instrumental')
        waveforms['instrumental'] = mix_orig - waveforms[instr]

    save_data = {
        'waveforms': waveforms,
        'sr': sr,
        'mix_orig': mix_orig,
        'instruments': instruments,
        'path': path,
        'normalize_params': (mean, std) if config.inference.get('normalize', False) else None
    }
    return save_data

def SE(path, myClearVoice):
    file_name = path.replace('_vocals', '_SE48K')
    output_wav = myClearVoice(input_path=path, online_write=False)
    #output_file = os.path.join(save_folder, f"{file_name}_SE48K.wav")
    myClearVoice.write(output_wav, output_path=file_name)
    return output_wav, file_name



torch.backends.cudnn.benchmark = True
parser = argparse.ArgumentParser(description='audio feat extraction')
parser.add_argument('--store_dir', default="/home/ubuntu/MyFiles/ruidi/datasets/batch-10/audio_se/")
parser.add_argument('--is_local', default=True)
parser.add_argument("--model_type", type=str, default='mel_band_roformer')
parser.add_argument("--extract_instrumental", action='store_true', default=False)
parser.add_argument("--disable_detailed_pbar", action='store_true')
parser.add_argument("--flac_file", action='store_true')
parser.add_argument("--pcm_type", type=str, default='PCM_24')
parser.add_argument("--use_tta", action='store_true')

args = parser.parse_args()

class Worker:
    def __init__(self):
        model_type = 'mel_band_roformer'
        config_path = '/home/ubuntu/MyFiles/projects/audio_feat/Music-Source-Separation-Training/ckpts/config_vocals_mel_band_roformer_kj.yaml'
        start_check_point = '/home/ubuntu/MyFiles/projects/audio_feat/Music-Source-Separation-Training/ckpts/MelBandRoformer.ckpt'
        device = "cuda"
        
        model, config = get_model_from_config(model_type, config_path)
        state_dict = torch.load(start_check_point, map_location=device)
        model.load_state_dict(state_dict)
        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        self.myClearVoice = ClearVoice(task='speech_enhancement', model_names=['MossFormer2_SE_48K'])

    def save_results(self, data, output_dir):
        path = data['path']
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

            if args.flac_file:
                output_file = os.path.join(save_folder, f"{file_name}_{instr}.flac")
                subtype = args.pcm_type
            else:
                output_file = os.path.join(save_folder, f"{file_name}_{instr}.wav")
                subtype = 'FLOAT'
            
            sf.write(output_file, estimates, data['sr'], subtype=subtype)
            results.append(output_file)
        return results

    def __call__(self, item):
        try:
            if args.is_local:
                vid_path = item['http_url']
                status = item.get('status', 0)
            else:
                vid_path = item['http_url'][0]
                status = item.get('status', [0])[0]
            
            status = int(float(status))
            if status != 0:
                return item

            # Step 1: 运行源分离
            separation_data = run_one(vid_path, self.model, args, self.config, self.device)

            # Step 2: 保存分离结果
            saved_files = self.save_results(separation_data, args.store_dir)
 
            # Step 3: 对每个分离结果进行语音增强
            for sep_file in saved_files:
                enhanced_audio, output_file = SE(sep_file, self.myClearVoice)
                #sf.write(output_file, enhanced_audio, 48000, subtype='PCM_16')

            item['status'] = [1] if not args.is_local else 1
        except Exception as e:
            print(f"Error processing {vid_path}: {str(e)}")
            item['status'] = [0] if not args.is_local else 0
        return item

csv_file_path = "/home/ubuntu/MyFiles/ruidi/DataProcess/0319_batch10_audio_last.csv"

if args.is_local:
    samples = list(csv.DictReader(open(csv_file_path, "r", encoding="utf-8-sig")))

    worker = Worker()

    for item in samples:
        worker(item)
else:
    samples = ray.data.read_csv(csv_file_path)

    predictions = samples.map_batches(
        Worker,
        num_gpus=0.5,
        batch_size=1,
        concurrency=16,
    )

    predictions.write_csv("/home/ubuntu/MyFiles/ruidi/log/batch-10/audio/")
