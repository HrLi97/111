from clearvoice import ClearVoice 
import sys

sys.path.append("/home/ubuntu/MyFiles/haoran/code/Music-Source-Separation-Training")

myClearVoice = ClearVoice(task='speech_separation', model_names=['MossFormer2_SS_16K'])

##1sd calling method: process an input waveform and return output waveform, then write to output_MossFormer2_SS_16K_s1.wav and output_MossFormer2_SS_16K_s2.wav
output_wav = myClearVoice(input_path='/home/ubuntu/MyFiles/haoran/code/Music-Source-Separation-Training/clearvoice/demo/第一集_220-224_SE48K.wav', online_write=False)
myClearVoice.write(output_wav, output_path='/home/ubuntu/MyFiles/haoran/code/Music-Source-Separation-Training/clearvoice/demo/第一集_220-224_SE48K_out.wav')

# #2nd calling method: process all wav files in 'path_to_input_wavs/' and write outputs to 'path_to_output_wavs'
# myClearVoice(input_path='samples/path_to_input_wavs_ss', online_write=True, output_path='samples/path_to_output_wavs')

# ##3rd calling method: process wav files listed in .scp file, and write outputs to 'path_to_output_wavs_scp/'
# myClearVoice(input_path='samples/scp/audio_samples_mix.scp', online_write=True, output_path='samples/path_to_output_wavs_scp')