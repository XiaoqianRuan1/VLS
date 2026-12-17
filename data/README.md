# Data Preparation
Our training pipeline consists of two stages. We use ShapeNet55 and Objaverse-LVIS for Vision-Language-Shape Pretraining, and ShapeNetPart and PartNetE for semantic part supervision during the Self-supervised fine-tuning. 

## Stage I: Vision-Language-Shape Pretraining
We adopt the rendered images, foreground masks, depth masks, camera parameters, and surface point clouds provided by ZeroShape for ShapeNet55 and Objaverse-LVIS. 
### SDF Generation
We generate SDF samples from the original 3D meshes using a modified version of the DISN preprocessing pipeline. Each mesh is normalized to fit within [−0.86, 0.86], and its signed distance field is computed on a 256³ volumetric grid. For each object, we sample 32,768 points, including near-surface and exterior points. The sampled coordinates are subsequently transformed into the coordinate system of the rendered images.

### Visual Feature Extraction
We associate visible near-surface SDF samples with dense visual features extracted from the rendered images. The available data indicates that CLIP ViT-B/16 patch features are reduced to 128 dimensions and associated with the corresponding 3D points. Points without valid visual correspondences are assigned zero-valued features.

## 3. Stage II: Self-supervised Fine-tuning
### 3.1. ShapeNetPart
### 3.2. PartNetE

## 4. Semantic Part Vocabulary

## 5. Dataset Directory Structure

## 6. Training and Validation Splits

## 7. Reproducibility Notes
