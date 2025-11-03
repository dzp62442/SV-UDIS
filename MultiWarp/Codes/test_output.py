# coding: utf-8
import argparse
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import imageio
from network import build_output_model, MultiWarpNetwork
from dataset import MultiWarpDataset
from utils.utils import *
from utils.timer import Timer
import os
import numpy as np
import cv2
from tqdm import tqdm
import glob
import setproctitle
from loguru import logger
from datetime import datetime
import yaml

import grid_res
grid_h = grid_res.GRID_H
grid_w = grid_res.GRID_W

PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))  # UDIS2/MultiWarp 文件夹
MODEL_DIR = os.path.join(PROJ_ROOT, 'model/')


def test(args):
    with open(os.path.join(PROJ_ROOT, 'config/test_cfg.yaml'), 'r', encoding='utf-8') as file:
        test_cfg = yaml.safe_load(file)
    with open(os.path.join(PROJ_ROOT, 'config/intrinsics.yaml'), 'r', encoding='utf-8') as file:
        intrinsics = yaml.safe_load(file)
    
    os.environ['CUDA_DEVICES_ORDER'] = "PCI_BUS_ID"
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    
    # define dataset
    logger.info('<==================== Loading data ===================>')
    test_data = MultiWarpDataset(config=test_cfg, intrinsics=intrinsics, is_train=False)
    test_loader = DataLoader(dataset=test_data, batch_size=test_cfg['batch_size'], num_workers=1, shuffle=False, drop_last=False)  # num_workers: the number of cpus
    total_samples = len(test_loader.dataset)
    logger.info('total samples: {}'.format(total_samples))

    # define the network
    logger.info('<==================== Defining network ===================>')
    net = MultiWarpNetwork(input_img_num=test_cfg['input_img_num'])
    if torch.cuda.is_available():
        net = net.cuda()
    net.eval()

    # 加载预训练模型
    logger.info('<==================== Loading ckpt ===================>')
    model_path = os.path.join(MODEL_DIR, test_cfg['model'])
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path)
        net.load_state_dict(checkpoint['model'])
        logger.info('load model from {} !'.format(model_path))
    else:
        logger.error('No pretrained model {} !'.format(model_path))


    logger.info('<==================== start testing ===================>')

    for i, batch_value in tqdm(enumerate(test_loader)):

        timer = Timer(newline=True)
        input_tensors, input_mask_tensors = [], []
        for img_idx in range(test_cfg['input_img_num']):
            input_tensor = batch_value[0][img_idx].float()
            input_mask_tensor = batch_value[1][img_idx].float()
            if torch.cuda.is_available():
                input_tensor = input_tensor.cuda()
                input_mask_tensor = input_mask_tensor.cuda()
            input_tensors.append(input_tensor)
            input_mask_tensors.append(input_mask_tensor)
        timer.update('load')

        with torch.no_grad():
            batch_out = build_output_model(net, input_tensors, input_mask_tensors)
        timer.update('forward')

        if (not batch_out['success']):  # 拼接失败情况处理
            logger.warning(f'Failed to stitch {test_data.get_path(i)} !!!')
            torch.cuda.empty_cache()
            continue

        final_warps = batch_out['final_warps']
        final_warp_masks = batch_out['final_warp_masks']
        final_meshes = batch_out['final_meshes']

        # 创建保存结果文件夹
        batch_path = test_data.get_path(i)
        path_ave_fusion = os.path.join(batch_path, 'ave_fusion/')
        os.makedirs(path_ave_fusion, exist_ok=True)
        path_warp = os.path.join(batch_path, 'warp/')
        os.makedirs(path_warp, exist_ok=True)
        path_mask = os.path.join(batch_path, 'mask/')
        os.makedirs(path_mask, exist_ok=True)

        for j in range(test_cfg['input_img_num']):
            final_warps[j] = ((final_warps[j][0]+1)*127.5).cpu().detach().numpy().transpose(1,2,0)
            final_warp_masks[j] = final_warp_masks[j][0].cpu().detach().numpy().transpose(1,2,0)
            final_meshes[j] = final_meshes[j][0].cpu().detach().numpy()

            if (test_cfg['draw_mesh']):
                draw_mesh_on_warp(final_warps[j], final_meshes[j])
                draw_mesh_on_warp(final_warp_masks[j], final_meshes[j])
            cv2.imwrite(os.path.join(path_warp, str(j) + ".jpg"), final_warps[j])
            cv2.imwrite(os.path.join(path_mask, str(j) + ".jpg"), final_warp_masks[j]*255)

        # 平均融合 ave_fusion = final_warp1 * (final_warp1/ (final_warp1+final_warp2+1e-6)) + final_warp2 * (final_warp2/ (final_warp1+final_warp2+1e-6))
        den = np.zeros_like(final_warps[0]) + 1e-6
        for j in range(test_cfg['input_img_num']):
            den += final_warps[j]
        ave_fusion = np.zeros_like(final_warps[0])
        for j in range(test_cfg['input_img_num']):
            ave_fusion += final_warps[j] * (final_warps[j] / den)
        cv2.imwrite(os.path.join(path_ave_fusion, batch_path.split('/')[-1]+"_"+str(test_cfg['input_img_num'])+".jpg"), ave_fusion)
        timer.update('save')
        timer.print(f'batch {i}, input_img_num {test_cfg["input_img_num"]}')

        torch.cuda.empty_cache()

    logger.info('<==================== end testing ===================>')


if __name__=="__main__":

    setproctitle.setproctitle("dzp")

    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    args = parser.parse_args()
    print(args)
    
    test(args)
