# SCIC: Self-Consistent Identity Calibration

## Installation

```bash
conda create -n scic python=3.8 -y
conda activate scic

conda install pytorch==2.0.0 torchvision==0.15.1 -c pytorch

pip install yacs
pip install timm
pip install tqdm
pip install ftfy
pip install regex
pip install pandas
pip install mat4py
```

## Data Preparation

Download the datasets ([AG-ReID.v1](https://github.com/huynguyen792/AG-ReID), [AG-ReID.v2](https://github.com/huynguyen792/AG-ReID.v2), [CARGO](https://github.com/LinlyAC/VDT-AGPReID), [LAGPeR](https://github.com/wangshining681/SeCap-AGPReID)), and then unzip them to `your_dataset_dir`:


## Training

For example, if you want to train SCIC on LAGPeR, modify `configs/scic.yml`:

```yaml
DATASETS:
   NAMES: 'lagper'
   ROOT_DIR: 'your_dataset_dir/LAGPeR'
OUTPUT_DIR: 'your_output_dir'
```

Then run:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --config_file configs/scic.yml
```

## Testing

For example, if you want to test SCIC on LAGPeR:

```bash
CUDA_VISIBLE_DEVICES=0 python test.py --config_file configs/scic.yml TEST.WEIGHT 'your_output_dir/ViT-B-16-SCIC.pth'
```