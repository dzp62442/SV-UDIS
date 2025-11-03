# <p align="center">ChatStitch: Visualizing Through Structures via Surround-View Unsupervised Deep Image Stitching with Collaborative LLM-Agents</p>
<p align="center">SV-UDIS, part of ChatStitch</p>

![image](sv-udis-framework.png)

# Installation

We implement this work with Ubuntu 20, RTX4090, and CUDA11.

```shell
conda create -n svudis python=3.8
conda activate svudis
pip install torch==1.10.1+cu111 torchvision==0.11.2+cu111 torchaudio==0.10.1 -f https://download.pytorch.org/whl/cu111/torch_stable.html
pip install setuptools==65.5.1
pip install -r requirements.txt
```

# Datasets

Download the datasets and put them in the `Datasets/` folder.

- For tow-image stitching: [UDIS-D-E](https://huggingface.co/datasets/dzp62442/SV-UDIS/blob/main/UDIS-D-E.zip)
- For multi-image stitching: [SV-UDIS-D](https://huggingface.co/datasets/dzp62442/SV-UDIS/blob/main/SV-UDIS-D.zip)

# Multi-Warp

## Testing

Download our released pre-trained weights and place them in the `MultiWarp/model` folder.
- For UDIS-D dataset: [pretrain_udis_e100.pth](https://huggingface.co/dzp62442/SV-UDIS/blob/main/pretrain_udis_e100.pth)
- For MCOV-SLAM dataset: [pretrain_mcov_e130.pth](https://huggingface.co/dzp62442/SV-UDIS/blob/main/pretrain_mcov_e130.pth)

Edit the parameters `input_img_num`, `data_path`, `sub_datasets`, and `model` in `MultiWarp/config/test_cfg.yaml`, then run:

```shell
cd MultiWarp/Codes
# Evaluate metrics
python test.py --gpu 0
# Generate the warped images and corresponding masks
python test_output.py --gpu 0
```

> Notes: use the UDIS-D-E dataset for two-image stitching, and the SV-UDIS-D dataset for multi-image stitching.

## Training

Download the pre-trained weight `warp.pth` released by [UDIS2](https://github.com/nie-lang/UDIS2), and place it in the `MultiWarp/model` folder. Edit the parameters `batch_size`, `data_path`, `sub_datasets`, and `model` in `MultiWarp/config/train_cfg.yaml`, then run:

```shell
cd MultiWarp/Codes
python train_dist.py --gpu 0
```

# Multi-Composition

Download the pre-trained weight `composition.pth` released by [UDIS2](https://github.com/nie-lang/UDIS2), and place it in the `MultiComposition/model` folder. Edit the parameters `input_img_num`, `data_path`, `sub_datasets`, and `model` in `MultiComposition/config/test_cfg.yaml`, then run:

```shell
cd MultiComposition/Codes
python test.py --gpu 0
```

------

## Citation

If you find our work helpful, please cite:

```
@ARTICLE{ChatStitch,
  author={Liang, Hao and Dong, Zhipeng and Chen, Kaixin and Li, Hao and Guo, Jiyuan and Yue, Yufeng and Fu, Mengyin and Yang, Yi},
  journal={IEEE Transactions on Circuits and Systems for Video Technology}, 
  title={ChatStitch: Visualizing Through Structures via Surround-View Unsupervised Deep Image Stitching with Collaborative LLM-Agents}, 
  year={2025},
  volume={},
  number={},
  pages={1-1},
  doi={10.1109/TCSVT.2025.3622736}
}
```

## Acknowledgements

We would like to express our gratitude to All ININ members for their support and encouragement. 

This project is developed with [UDIS2](https://github.com/nie-lang/UDIS2). We thank the original authors for their excellent work.
