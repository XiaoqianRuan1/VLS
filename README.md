# VLS: A Vision-Language-Shape Model for Open-Vocabulary Partonomic 3D Reconstruction
## 🤗 Environment Setup
### Install Requirements
We test our code on Linux with Python 3.9, PyTorch 2.8.0 and CUDA 12.8. Please install PyTorch via the [official](https://pytorch.org/) site first, then install the other requirements:

  ```bash
  conda create -n vls python=3.9 -y
  conda activate vls

  pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  pip install -r requirements.txt
  pip install git+https://github.com/openai/CLIP.git

  # for chamfer distance
  cd external/chamfer3D
  python3 setup.py install
  cd ../..
  # for multi-scale deformable attention
  cd external/ms_deform_attn
  python3 setup.py build install
  cd ../..
  ```

  Building the two CUDA extensions requires a CUDA 12.x toolkit (`nvcc`) and gcc ≤ 14. If your default gcc is newer,
  point the build to a compatible compiler, e.g. `export CC=gcc-13 CXX=g++-13`.

  Alternatively, run our one-step script, which performs all the steps above in a fresh virtual environment, picks a
  compatible gcc automatically and runs a sanity check:

  ```bash
  bash install.sh
  source envs/ovp3r_pointwise/bin/activate
  ```
## 🎁 Checkpoints
| Model | Description | Date | Size | Huggingface |
  |-------|-------------|------|------|-------------|
  | VLS | Point-wise open-vocabulary partonomic reconstruction | 2026-03-01 | 193M |
  [Download](https://huggingface.co/<user>/<model_repo>/blob/main/latest.ckpt) |
  | DPT-Depth | Depth backbone used for initialization / training | 2026-03-01 | – |
  [Download](https://huggingface.co/<user>/<model_repo>/blob/main/depth.ckpt) |
