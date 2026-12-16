# VLS: A Vision-Language-Shape Model for Open-Vocabulary Partonomic 3D Reconstruction
## 🤗 Environment Setup
### Install Requirements
  ```bash
  conda create -n vls python=3.9 -y
  conda activate vls

  pip install -r requirements.txt

  # for chamfer distance
  cd external/chamfer3D
  python3 setup.py install
  cd ../..
  # for multi-scale deformable attention
  cd external/ms_deform_attn
  python3 setup.py build install
  cd ../..
  ```

## 🎁 Checkpoints
The pretrained model VLS is available on Hugging Face. Please refer to the model card there for more details.
| Model| Link |
  |-------|------------|
  | VLS | [Download](https://huggingface.co/xiaoqian12/VLS/blob/main/latest.ckpt)|
