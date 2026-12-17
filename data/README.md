# Data Preparation
Our training pipeline consists of two stages. We use ShapeNet55 and Objaverse-LVIS for Vision-Language-Shape Pretraining, and ShapeNetPart and PartNetE for semantic part supervision during the Self-supervised fine-tuning. 

## Stage I: Vision-Language-Shape Pretraining
We adopt the rendered images, foreground masks, depth masks, camera parameters, and surface point clouds provided by ZeroShape for ShapeNet55 and Objaverse-LVIS. 
### SDF Generation
We generate SDF samples from the original 3D meshes using a modified version of the DISN preprocessing pipeline. Each mesh is normalized to fit within [−0.86, 0.86], and its signed distance field is computed on a 256³ volumetric grid. For each object, we sample 32,768 points, including near-surface and exterior points. The sampled coordinates are subsequently transformed into the coordinate system of the rendered images.

### Visual Feature Extraction
We associate visible near-surface SDF samples with dense visual features extracted from the rendered images. The available data indicates that CLIP ViT-B/16 patch features are reduced to 128 dimensions and associated with the corresponding 3D points. Points without valid visual correspondences are assigned zero-valued features.

## Stage II: Self-supervised Fine-tuning
### Image Rendering
ShapeNetPart reuses the RGB images, masks, depths, and camera parameters of ZeroShape ShapeNet55. PartNetE objects are rendered from 24 viewpoints. Depths come from PyTorch3D after normalizing each mesh by its bounding box. 

### Point-wise Part Labels
Every SDF sample gets the label of the part it belongs to. ShapeNetPart labels come from the official ShapeNetPart annotations. Surface points are labelled by nearest neighbor after aligning the annotation to the ShapeNet mesh. PartNet labels come from the PartNet-Mobility part segmentation. 
