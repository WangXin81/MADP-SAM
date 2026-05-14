# MADP-SAM
## Introduction

**MADP-SAM** is an open-source  semantic segmentation toolbox based on PyTorch
which mainly focuses on developing advanced SAM for remote sensing image semantic segmentation. 

Our proposed method is based on Segment Anything model and adapt it to remote sensing image semantic segmentation.

## Major Features

- Unified Benchmark

  we provide a unified training script for various segmentation methods.
  
- Simple and Effective

  Thanks to **pytorch lightning** and **timm** , the code is easy for further development.
  
- Supported Remote Sensing Datasets
 
  - [ISPRS Vaihingen and Potsdam](https://www.isprs.org/education/benchmarks/UrbanSemLab/default.aspx) 
  
- MADP-SAM Training and Testing

  
  
## Folder Structure

Prepare the following folders to organize this repo:
```none
airs
├── MADP-SAM (code)
├── pretrained_models (pretrained weights of backbones, such as SAM-b)
├── segment_anything (the main network code)
├── dataset
│   ├── vaihingen
│   │   ├── train_images (original)
│   │   ├── train_masks (original)
│   │   ├── test_images (original)
│   │   ├── test_masks (original)
│   ├── potsdam (the same with vaihingen)
```

## Install
```
conda create -n sam python=3.8
conda activate sam
pip install torch==1.12.0+cu116 torchvision==0.13.0+cu116 torchaudio==0.12.0 --extra-index-url https://download.pytorch.org/whl/cu116
pip install -r requirements.txt
```

## Data Preprocessing

Download the datasets from the official website and split them yourself. 

## Training
```
python MADP-SAM/train.py --AdamW
```
## Testing

```
python MADP-SAM/test.py --rgb 
```
## Acknowledgement
Our work is built on the codebase of [SAM-LST](https://github.com/11yxk/SAM-LST)

