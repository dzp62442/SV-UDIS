# coding: utf-8
import argparse
import torch
from torch.utils.data import DataLoader
from network import build_composition_model, MultiCompositionNetwork
from dataset import *
from utils.timer import Timer
import os
import numpy as np
import cv2
import setproctitle
from loguru import logger
from tqdm import tqdm
import yaml


PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))  # UDIS2/MultiComposition 文件夹
MODEL_DIR = os.path.join(PROJ_ROOT, 'model/')


def test(args):
    with open(os.path.join(PROJ_ROOT, 'config/test_cfg.yaml'), 'r', encoding='utf-8') as file:
        test_cfg = yaml.safe_load(file)

    os.environ['CUDA_DEVICES_ORDER'] = "PCI_BUS_ID"
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # define dataset
    logger.info('<==================== Loading data ===================>')
    test_data = MultiCompositionDataset(config=test_cfg, is_train=False)
    test_loader = DataLoader(dataset=test_data, batch_size=test_cfg['batch_size'], num_workers=1, shuffle=False, drop_last=False)  # num_workers: the number of cpus
    total_samples = len(test_loader.dataset)
    logger.info('total samples: {}'.format(total_samples))

    # define the network
    logger.info('<==================== Defining network ===================>')
    net = MultiCompositionNetwork()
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
        warp_tensors, mask_tensors = [], []
        for img_idx in range(test_cfg['input_img_num']):
            warp_tensor = batch_value[0][img_idx].float()
            mask_tensor = batch_value[1][img_idx].float()
            if torch.cuda.is_available():
                warp_tensor = warp_tensor.cuda()
                mask_tensor = mask_tensor.cuda()
            warp_tensors.append(warp_tensor)
            mask_tensors.append(mask_tensor)
        timer.update('load')

        with torch.no_grad():
            batch_out = build_composition_model(net, warp_tensors, mask_tensors)
        timer.update('forward')

        stitched_image = batch_out['stitched_image']
        learned_masks = batch_out['learned_masks']

        # 创建保存结果文件夹
        batch_path = test_data.get_path(i)
        path_final_composition = os.path.join(batch_path, 'composition/')
        os.makedirs(path_final_composition, exist_ok=True)
        path_learn_mask = os.path.join(batch_path, 'learn_mask/')
        os.makedirs(path_learn_mask, exist_ok=True)
        
        stitched_image = ((stitched_image[0]+1)*127.5).cpu().detach().numpy().transpose(1,2,0)
        cv2.imwrite(os.path.join(path_final_composition, batch_path.split('/')[-1]+"_"+str(test_cfg['input_img_num'])+".jpg"), stitched_image)
        for j in range(test_cfg['input_img_num']):
            learned_masks[j] = ((learned_masks[j][0]*255).cpu().detach().numpy().transpose(1,2,0))
            cv2.imwrite(os.path.join(path_learn_mask, str(j) + ".jpg"), learned_masks[j])
        timer.update('save')
        timer.print(f'batch {i}, input_img_num {test_cfg["input_img_num"]}')

    logger.info('<==================== end testing ===================>')


if __name__=="__main__":

    setproctitle.setproctitle("dzp")

    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    args = parser.parse_args()
    print(args)

    test(args)