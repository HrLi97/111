from typing import Optional, Union
from contextlib import contextmanager
from transformers.utils import (
    ModelOutput,
)
from collections import UserDict, defaultdict
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.pipelines.automatic_speech_recognition import ffmpeg_read
from transformers.pipelines.automatic_speech_recognition import chunk_iter, rescale_stride
import requests
import numpy as np

import argparse
# import torchaudio
import os
import csv
import ray
# from audio_separator.separator import Separator
# os.environ['CUDA_VISIBLE_DEVICES'] = '3'

# Specify the path to the FFmpeg executable, ffmpeg need > 4.4
# os.environ["TORCHAUDIO_EXTENSIONS_FFMPEG"] = "/usr/bin/ffsadmpeg"

# def speech_file_to_array_fn(path):
#     speech_array, sampling_rate = torchaudio.load(path, backend="ffmpeg")
#     resampler = torchaudio.transforms.Resample(sampling_rate, 16000)
#     speech = resampler(speech_array).squeeze().numpy()  # 左声道，加载视频片段的全部音频数据，numpy 类型
#     if len(speech.shape) == 2:
#         speech = speech[0]
#     return speech

def download_video(url, filename):
    response = requests.get(url, stream=True)
    with open(filename, 'wb') as file:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                file.write(chunk)
    print(f"{filename} 下载完成")



# whisper
class AudioFeaturePipeline:
    def __init__(
            self,
            model,
            processor,
            device: Union[int, "torch.device"] = 0,
            torch_dtype: Optional[Union[str, "torch.dtype"]] = None
    ):
        self.model = model
        self.feature_extractor = processor.feature_extractor
        self.torch_dtype = torch_dtype

        self.device = torch.device(f"cuda:{device}")
        self.model.to(self.device, self.torch_dtype)

    def preprocess(self, inputs, chunk_length_s=0, stride_length_s=None):
        if isinstance(inputs, str):
            if inputs.startswith("http://") or inputs.startswith("https://"):
                # We need to actually check for a real protocol, otherwise it's impossible to use a local file
                # like http_huggingface_co.png
                inputs = requests.get(inputs).content
            else:
                with open(inputs, "rb") as f:
                    inputs = f.read()

        if isinstance(inputs, bytes):
            inputs = ffmpeg_read(inputs, self.feature_extractor.sampling_rate)

        stride = None
        extra = {}

        if chunk_length_s:
            if stride_length_s is None:
                stride_length_s = chunk_length_s / 6

            if isinstance(stride_length_s, (int, float)):
                stride_length_s = [stride_length_s, stride_length_s]

            # XXX: Carefuly, this variable will not exist in `seq2seq` setting.
            # Currently chunking is not possible at this level for `seq2seq` so
            # it's ok.
            align_to = getattr(self.model.config, "inputs_to_logits_ratio", 1)
            chunk_len = int(round(chunk_length_s * self.feature_extractor.sampling_rate / align_to) * align_to)
            stride_left = int(round(stride_length_s[0] * self.feature_extractor.sampling_rate / align_to) * align_to)
            stride_right = int(round(stride_length_s[1] * self.feature_extractor.sampling_rate / align_to) * align_to)

            if chunk_len < stride_left + stride_right:
                raise ValueError("Chunk length must be superior to stride length")

            for item in chunk_iter(
                    inputs, self.feature_extractor, chunk_len, stride_left, stride_right, self.torch_dtype
            ):
                yield item

    def _forward(self, model_inputs, **generate_kwargs):
        attention_mask = model_inputs.pop("attention_mask", None)
        stride = model_inputs.pop("stride", None)
        num_frames = model_inputs.pop("num_frames", None)
        is_last = model_inputs.pop("is_last")

        if stride is not None and num_frames is not None:
            raise ValueError("num_frames must be used only when stride is None")

        inputs = model_inputs.pop("input_features")

        tokens = self.model.generate(
            inputs=inputs,
            attention_mask=attention_mask,
            **generate_kwargs,
        )
        out = {"tokens": tokens['encoder_hidden_states'][-1]}  # last hidden states

        if stride is not None:
            # Send stride to `postprocess`.
            # it needs to be handled there where
            # the pieces are to be concatenated.
            ratio = 1 / 320
            if isinstance(stride, tuple):
                out["stride"] = rescale_stride([stride], ratio)[0]
            else:
                out["stride"] = rescale_stride(stride, ratio)

        # if stride is not None:
        #     out["stride"] = stride

        # Leftover
        extra = model_inputs
        return {"is_last": is_last, **out, **extra}

    def postprocess(self, model_outputs):
        final_items = []
        key = "tokens"
        stride = None

        for outputs in model_outputs:
            items = outputs[key].numpy()
            stride = outputs.get("stride", None)

            if stride is not None:
                total_n, left, right = stride
                right_n = total_n - right
                items = items[:, left:right_n]

            final_items.append(items)

        items = np.concatenate(final_items, axis=1)
        items = items.squeeze(0)

        return items

    def _sanitize_parameters(
            self,
            chunk_length_s=None,
            stride_length_s=None,
            generate_kwargs=None,
    ):
        # No parameters on this pipeline right now
        preprocess_params = {}
        if chunk_length_s is not None:
            preprocess_params["chunk_length_s"] = chunk_length_s
        if stride_length_s is not None:
            preprocess_params["stride_length_s"] = stride_length_s

        forward_params = defaultdict(dict)
        if generate_kwargs is not None:
            forward_params.update(generate_kwargs)

        postprocess_params = {}

        return preprocess_params, forward_params, postprocess_params

    def get_inference_context(self):
        return torch.no_grad

    @contextmanager
    def device_placement(self):
        """
        Context Manager allowing tensor allocation on the user-specified device in framework agnostic way.

        Returns:
            Context manager

        """
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                yield
        else:
            yield

    def _ensure_tensor_on_device(self, inputs, device):
        if isinstance(inputs, ModelOutput):
            return ModelOutput(
                {name: self._ensure_tensor_on_device(tensor, device) for name, tensor in inputs.items()}
            )
        elif isinstance(inputs, dict):
            return {name: self._ensure_tensor_on_device(tensor, device) for name, tensor in inputs.items()}
        elif isinstance(inputs, UserDict):
            return UserDict({name: self._ensure_tensor_on_device(tensor, device) for name, tensor in inputs.items()})
        elif isinstance(inputs, list):
            return [self._ensure_tensor_on_device(item, device) for item in inputs]
        elif isinstance(inputs, tuple):
            return tuple([self._ensure_tensor_on_device(item, device) for item in inputs])
        elif isinstance(inputs, torch.Tensor):
            return inputs.to(device)
        else:
            return inputs

    def forward(self, model_inputs, **forward_params):
        with self.device_placement():
            inference_context = self.get_inference_context()
            with inference_context():
                model_inputs = self._ensure_tensor_on_device(model_inputs, device=self.device)
                model_outputs = self._forward(model_inputs, **forward_params)
                model_outputs = self._ensure_tensor_on_device(model_outputs, device=torch.device("cpu"))
        return model_outputs

    def __call__(self, inputs, **kwargs):
        preprocess_params, forward_params, postprocess_params = self._sanitize_parameters(**kwargs)

        all_outputs = []
        for model_inputs in self.preprocess(inputs, **preprocess_params):
            model_outputs = self.forward(model_inputs, **forward_params)
            all_outputs.append(model_outputs)
        outputs = self.postprocess(all_outputs, **postprocess_params)
        return outputs



parser = argparse.ArgumentParser(description='audio feat extraction')
parser.add_argument("--save_path", default="/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/FLN/data/saved_vid_root/whisper_feat/")
parser.add_argument('--is_local', type=bool, default=False)
parser.add_argument("--convert_fps", default=False)
args = parser.parse_args()


class Worker:
    def __init__(self):

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        model_id = "/home/ubuntu/MyFiles/projects/audio_feat/ckpts/whisper-small"
        # model_id = "/home/ubuntu/MyFiles/projects/audio_feat/ckpts/whisper-large-v3-turbo"

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True
        )
        model.to(device)

        processor = AutoProcessor.from_pretrained(model_id)

        self.generate_kwargs = {
            "return_dict_in_generate": True,
            "output_hidden_states": True,
        }

        self.pipe = AudioFeaturePipeline(model, processor=processor, torch_dtype=torch.float16)

    def __call__(self, item):
        if args.is_local:
            vid_path = item['file_path']
        else:
            vid_path = item['file_path'][0]
        try:
            #vid_name = os.path.basename(vid_path).split('?OSS')[0]  # oss_url
            vid_name = os.path.basename(vid_path)
            up_id = vid_path.split(".wav")[0].split('/')[-2]

            saved_npy_folder = os.path.join(args.save_path, up_id)

            # saved_audio_folder = saved_npy_folder.replace('whisper', 'audio')
    
            # out_last_encoder_hidden_state = self.pipe(os.path.join(saved_audio_folder, vid_name.replace(".mp4", "_vocals.wav")), chunk_length_s=30, generate_kwargs=self.generate_kwargs)
            out_last_encoder_hidden_state = self.pipe(vid_path, chunk_length_s=30, generate_kwargs=self.generate_kwargs)

            print(out_last_encoder_hidden_state.shape)
            
            os.makedirs(saved_npy_folder, exist_ok=True)
            np.save(os.path.join(saved_npy_folder, vid_name.replace(".wav", ".npy")), out_last_encoder_hidden_state)
            item['status'] = [1]

        except Exception as e:
            print(f"!!!!!!!!!!!! Error process {vid_path}")
            print('Reason:', e)
            item['status'] = [0]
        return item


csv_file_path = "/home/ubuntu/MyFiles/haoran/code/Data_process_talking/process_for_tvshow/data/FLN/wav-input.csv"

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
        concurrency=46,
    )

    predictions.write_csv("/home/ubuntu/MyFiles/ruidi/log/teeth_and_mouth/batch-2/whisper/")

