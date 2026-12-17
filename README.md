# VLS: A Vision-Language-Shape Model for Open-Vocabulary Partonomic 3D Reconstruction
## NeurIPS 2026 
<p align="center">
  <img src="motivation.png" width="80%">
  <br>
</p>

## Environment Setup
### Install Requirements
  ```bash
  conda create -n vls python=3.9 -y
  conda activate vls

  pip install -r requirements.txt
  ```

  Build Chamfer Distance evaluation from source
  ```
  cd external/chamfer3D
  python3 setup.py install
  cd ../..
  ```
  Build Deformable Attention module from source
  ```
  cd external/ms_deform_attn
  python3 setup.py build install
  cd ../..
  ```

## Checkpoints
The pretrained model VLS is available on Hugging Face. Please refer to the model card there for more details.
| Model| Description | Link |
  |-------|------------|------------------|
  |Distill |Vision-Language-Shape Pretraining | [Download](https://huggingface.co/xiaoqian12/VLS/resolve/main/distill.ckpt)|
  | VLS | Self-Supervised Finetuning | [Download](https://huggingface.co/xiaoqian12/VLS/resolve/main/shape.ckpt)|

## Data Preparation
Our training pipeline involves four datasets across two training stages.
Please refer to [Data Preparation](data/README.md) for details. 



## Inference
Given an input image, its foreground mask, and a list of part names, VLS outputs the colored 3D mesh.
```
python vls_pipeline.py --ckpt <ckpt_dest> --images_dir <image_folder> --masks_dir <mask_folder> --category <category> --part_name <part_name_list> --out_dir <output_folder>
```

## Evaluation
To evaluate VLS, please run:
```
python evaluate.py --yaml=options/distill.yaml --ckpt=<ckpt> --name=eval --data.dataset_test=shapenetpart --category="<category>" --eval.vox_res=128 --eval.icp=true
```

## Training
The training pipeline consists of two stages.
### Stage1: Vision-Language-Shape Pretraining
```
python train.py --yaml=options/distill.yaml --name=vls_stage1 --optim.sched=false --max_epoch=15
```
### Stage2: Self-supervised Fine-tuning
Initialize the model using the checkpoint obtained from stage1.
```
python train.py --yaml=options/visual.yaml --name=vls_stage2 --load=<distill/best.ckpt>
```

## Acknowledgements
Our implementation and data processing build upon ZeroShape, DISN, CLIP, and PyTorch3D. We thank these authors for making their code and data publicly available.

## Reference
Please use the following BibTeX entry if you find our work helpful!
```
@article{ruanvls,
  title={VLS: A Vision-Language-Shape Model for Open-Vocabulary Partonomic 3D Reconstruction},
  author={Ruan, Xiaoqian and Yu, Pei and Jia, Dian and Park, Hyeonjeong and Xiong, Peixi and Tang, Wei}
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```
