import torch
import os
import sys
sys.path.append("/home/ubuntu/MyFiles/haoran/code/Data_process_talking/AdaFace-master/")
import numpy as np
from face_alignment1 import mtcnn
import net
from PIL import Image
import cv2
import torch.nn.functional as F

mtcnn_model = mtcnn.MTCNN(device='cuda:0', crop_size=(112, 112))

def get_aligned_face(image_path, rgb_pil_image=None):
    if rgb_pil_image is None:
        img = Image.open(image_path).convert('RGB')
    else:
        assert isinstance(rgb_pil_image, Image.Image), 'Face alignment module requires PIL image or path to the image'
        img = rgb_pil_image
    try:
        bboxes, faces = mtcnn_model.align_multi(img, limit=1)
        face = faces[0]
    except Exception as e:
        print('Face detection Failed due to error.')
        print(e)
        face = None
    return face

def get_aligned_face_ndarry(image):
    # try:
    bboxes, faces = mtcnn_model.align_multi(image, limit=1)
    if not faces:
        return None
    else:
        face = faces[0]
    # except Exception as e:
    #     print('Face detection Failed due to error.')
    #     print(e)
    #     face = None
        return face


adaface_models = {
    # 'ir_50':"pretrained/adaface_ir50_ms1mv2.ckpt",
    'ir_50':"/home/ubuntu/MyFiles/haoran/code/Data_process_talking/pipeline_for_i2i_person/utile/adaface_ir50_ms1mv2.ckpt"
}

def load_pretrained_model(architecture='ir_50'):
    # load model and pretrained statedict
    assert architecture in adaface_models.keys()
    model = net.build_model(architecture)
    statedict = torch.load(adaface_models[architecture])['state_dict']
    model_statedict = {key[6:]:val for key, val in statedict.items() if key.startswith('model.')}
    model.load_state_dict(model_statedict)
    model.eval()
    return model

def to_input(pil_rgb_image):
    np_img = np.array(pil_rgb_image)
    brg_img = ((np_img[:,:,::-1] / 255.) - 0.5) / 0.5
    tensor = torch.tensor([brg_img.transpose(2,0,1)]).float()
    return tensor

class AdaFaceMatcher:
    def __init__(self,
                 architecture: str = 'ir_50',
                 adaface_ckpt: str = None,
                 device: str = None):
        """
        architecture: 对应于 adaface_models 中的 key
        adaface_ckpt: 如果不传，将从 adaface_models[architecture] 读取
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # 1) 加载模型
        if adaface_ckpt is None:
            adaface_ckpt = adaface_models[architecture]
        self.model = load_pretrained_model(architecture).to(self.device)
        self.model.eval()

    def _preprocess(self, img_bgr: np.ndarray) -> torch.Tensor:
        if img_bgr is None or (isinstance(img_bgr, np.ndarray) and img_bgr.size == 0):
            raise ValueError("Empty image passed to face similarity preprocess")

        # BGR -> RGB -> PIL
        if isinstance(img_bgr, np.ndarray):
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(img)
        # img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        # pil = Image.fromarray(img_rgb)
        # print(pil.shape,"pilpilpilpilpil")
        aligned_rgb_img = get_aligned_face_ndarry(pil)
        # print(aligned_rgb_img.shape,"aligned_rgb_imgaligned_rgb_imgaligned_rgb_img")
        # to_input 会做归一化并转成 Tensor
        if aligned_rgb_img:
            tensor = to_input(aligned_rgb_img).to(self.device)  # [1,3,112,112]
            return tensor,True
        else:
            return None,False

    def get_embedding(self, img_bgr: np.ndarray) -> torch.Tensor:

        inp, flag = self._preprocess(img_bgr)
        if flag:
            with torch.no_grad():
                feat, _ = self.model(inp)       # feat: [1, C]
            feat = F.normalize(feat, p=2, dim=1)
            return feat,True
        else:
            return 0,False

    def predict_similarity(self,img1_bgr: np.ndarray,img2_bgr: np.ndarray) -> float:
        e1,flag1 = self.get_embedding(img1_bgr)   # [1,C]
        e2,flag2 = self.get_embedding(img2_bgr)   # [1,C]
        if flag1 and flag2:
            sim = (e1 @ e2.T).item()
            return sim
        else:
            return 0

    
def save_and_visual(best_faces,out_dir):
    out_dir = os.path.join(out_dir,"ref_img")
    os.makedirs(out_dir, exist_ok=True)

    for i, entry in enumerate(best_faces):
        face = entry['face']
        body = entry['body']
        fidx = entry['frame_idx']
        bidx = entry['box_idx']
        score = entry["score"]
        output_msg = entry["output_msg"]

        face_path = os.path.join(out_dir, f"face_{i}_f{fidx}_b{bidx}.jpg")
        body_path = os.path.join(out_dir, f"body_{i}_f{fidx}_b{bidx}.jpg")
        cv2.imwrite(face_path, face)
        cv2.imwrite(body_path, body)
