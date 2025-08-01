<div align="center">

# TransDiff: Diffusion-Based Method for Manipulating Transparent Objects Using a Single RGB-D Image

**ICRA 2025**

*Haoxiao Wang¹*, Kaichen Zhou¹*, Binrui Gu¹, Zhiyuan Feng², Weijie Wang³, Peilin Sun³, Yicheng Xiao⁴, Jianhua Zhang¹, Hao Dong¹*

¹Peking University, ²Tsinghua University, ³Zhejiang University, ⁴Southeast University

*equal contributions, *corresponding author

______________________________________________________________________

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#training">Training</a> •
  <a href="#testing">Testing</a> •
  <a href="#results">Results</a> •
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2503.12779" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/arXiv-2503.12779-b31b1b.svg" alt="arXiv">
  </a>
  <a href="https://wang-haoxiao.github.io/TransDiff/" target="_blank" rel="noopener noreferrer">
    <img src="https://img.shields.io/badge/Project-Page-green.svg" alt="Project Page">
  </a>
  <img src="https://img.shields.io/badge/python-%20%203.9-blue.svg" alt="python">
  <a href="https://github.com/duanyiqun/DiffusionDepth/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="license">
  </a>
</p>

______________________________________________________________________

<br>
<img src="imgs/pipeline-2.png" width="800" alt="TransDiff Overview" align="center" />

</div>
TransDiff presents a diffusion-based method for depth estimation of transparent objects. By leveraging RGB cues like edges and normals, our model gradually refines depth through a denoising process. Despite the challenges of reflection and refraction, TransDiff achieves accurate, material-agnostic depth maps and outperforms existing methods on both synthetic and real-world datasets.

### Dataset

Download the ClearGrasp dataset from [ClearGrasp](https://sites.google.com/view/cleargrasp/data). This dataset contains RGB-D images of transparent objects for depth completion and manipulation tasks.

### Dataset Structure

```
data/
├── cleargrasp/
│   ├── train/
│   │   ├── rgb/
│   │   ├── depth/
│   │   ├── mask/
│   │   └── init_depth/
│   └── test/
│       ├── rgb/
│       ├── depth/
│       ├── mask/
│       └── init_depth/
└── data_json/
    └── cleargrasp_train_0_1.json
```

### Installation

#### Prerequisites

Our released implementation is tested on:

- Ubuntu 20.04 / Ubuntu 22.04
- Python 3.10.x 
- NVIDIA CUDA 12.4
- 8x NVIDIA GTX 4090 / 8x NVIDIA A100 RTX GPUs

#### Environment

```bash
conda create -n transdiff python=3.10
conda activate transdiff
pip install -r requirements.txt
```

### Training

#### Quick Start Script

Use the provided script for ClearGrasp dataset:

```bash
cd src
chmod +x run_cleargrasp.sh
./run_cleargrasp.sh
```

**Script contents:**
```bash
#!/bin/bash
python main.py \
    --dir_data DATA_PATH \
    --data_name CLEARGRASP \
    --split_json DATA_JSON_PATH \
    --patch_height 144 --patch_width 256 \
    --gpus 0,1,2,3,4,5,6,7 \
    --loss "1.0*L1+1.0*L2+1.0*DDIM" \
    --epochs 30 \
    --batch_size 64 \
    --max_depth 1.5 \
    --save CLEARGRASP_results \
    --model_name Transdiff_Diffusion \
    --backbone_module swin \
    --backbone_name swin_large_naive_l4w722422k \
    --head_specify DDIMDepthEstimate_Swin_ADDHAHI \
```

### Testing

#### Inference on Test Set

```bash
python main.py \
    --dir_data DATA_PATH \
    --data_name CLEARGRASP \
    --split_json DATA_JSON_PATH \
    --patch_height 144 --patch_width 256 \
    --gpus 0 \
    --max_depth 1.5 \
    --batch_size 1 \
    --test_only \
    --pretrain path/to/trained/model.pt \
    --save test_results \
    --save_image \
    --model_name Transdiff_Diffusion \
    --backbone_module swin \
    --backbone_name swin_large_naive_l4w722422k \
    --head_specify DDIMDepthEstimate_Swin_ADDHAHI
```


### Common Installation Issues

**1. MMDetection Installation:**
```bash
# If mmdet installation fails, try:
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
mim install mmdet
```

**2. OpenEXR Installation:**
```bash
# On Ubuntu/Debian:
sudo apt-get install libopenexr-dev

# On CentOS/RHEL:
sudo yum install OpenEXR-devel

# Using conda:
conda install -c conda-forge openexr-python
```



## Citation

If you find this work useful in your research, please cite:

```bibtex
@article{wang2025transdiff,
  title={Transdiff: Diffusion-based method for manipulating transparent objects using a single rgb-d image},
  author={Wang, Haoxiao and Zhou, Kaichen and Gu, Binrui and Feng, Zhiyuan and Wang, Weijie and Sun, Peilin and Xiao, Yicheng and Zhang, Jianhua and Dong, Hao},
  journal={arXiv preprint arXiv:2503.12779},
  year={2025}
}
```