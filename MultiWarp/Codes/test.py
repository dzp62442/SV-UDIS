# coding: utf-8
import argparse
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import imageio
from network import cal_ref_tar_ids, build_model, MultiWarpNetwork
from dataset import MultiWarpDataset
import os
import numpy as np
import skimage
import cv2
import setproctitle
from loguru import logger
import yaml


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
    psnr_list = []
    ssim_list = []

    for i, batch_value in enumerate(test_loader):

        input_tensors, input_mask_tensors = [], []
        for img_idx in range(test_cfg['input_img_num']):
            input_tensor = batch_value[0][img_idx].float()
            input_mask_tensor = batch_value[1][img_idx].float()
            if torch.cuda.is_available():
                input_tensor = input_tensor.cuda()
                input_mask_tensor = input_mask_tensor.cuda()
            input_tensors.append(input_tensor)
            input_mask_tensors.append(input_mask_tensor)

        if torch.cuda.is_available():

            with torch.no_grad():
                out_dicts, ref_ids, tar_ids = build_model(net, input_tensors, input_mask_tensors, is_training=False)

            psnr, ssim = 0, 0  # 一个batch中的多张图像的平均psnr和ssim
            for j, (ref, tar) in enumerate(zip(ref_ids, tar_ids)):
                tps_warp_mask = out_dicts[j]['tps_warp_mask']
                tps_warp = out_dicts[j]['tps_warp']

                tps_warp_np = ((tps_warp[0]+1)*127.5).cpu().detach().numpy().transpose(1,2,0)
                tps_warp_mask_np = tps_warp_mask[0].cpu().detach().numpy().transpose(1,2,0)
                inpu1_np = ((input_tensors[ref][0]+1)*127.5).cpu().detach().numpy().transpose(1,2,0)

                # calculate psnr/ssim
                psnr += skimage.measure.compare_psnr(inpu1_np*tps_warp_mask_np, tps_warp_np*tps_warp_mask_np, 255)
                ssim += skimage.measure.compare_ssim(inpu1_np*tps_warp_mask_np, tps_warp_np*tps_warp_mask_np, data_range=255, multichannel=True)

            psnr /= (test_cfg['input_img_num'] - 1)
            ssim /= (test_cfg['input_img_num'] - 1)
            print('i = {}, psnr = {:.6f}, ssim = {:.6f}'.format(i+1, psnr, ssim))

            psnr_list.append(psnr)
            ssim_list.append(ssim)
            torch.cuda.empty_cache()

    logger.info('<==================== Analysis ===================>')
    thirty_percent_index = int(total_samples * 0.3)
    sixty_percent_index = int(total_samples * 0.6)
    
    psnr_list.sort(reverse = True)
    psnr_list_30 = psnr_list[0 : thirty_percent_index]
    psnr_list_60 = psnr_list[thirty_percent_index: sixty_percent_index]
    psnr_list_100 = psnr_list[sixty_percent_index: -1]
    print("[psnr] top 30%: ", np.mean(psnr_list_30))
    print("[psnr] top 30~60%: ", np.mean(psnr_list_60))
    print("[psnr] top 60~100%: ", np.mean(psnr_list_100))
    logger.info('[psnr] average: {}'.format(np.mean(psnr_list)))

    ssim_list.sort(reverse = True)
    ssim_list_30 = ssim_list[0 : thirty_percent_index]
    ssim_list_60 = ssim_list[thirty_percent_index: sixty_percent_index]
    ssim_list_100 = ssim_list[sixty_percent_index: -1]
    print("[ssim] top 30%: ", np.mean(ssim_list_30))
    print("[ssim] top 30~60%: ", np.mean(ssim_list_60))
    print("[ssim] top 60~100%: ", np.mean(ssim_list_100))
    logger.info('[ssim] average: {}'.format(np.mean(ssim_list)))
    
    logger.info('<==================== end testing ===================>')


if __name__=="__main__":

    setproctitle.setproctitle("dzp")

    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    args = parser.parse_args()
    print(args)
    
    test(args)
