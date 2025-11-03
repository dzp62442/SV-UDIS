from torch.utils.data import Dataset
import  numpy as np
import cv2, torch
import os
import glob
import re
from collections import OrderedDict
import random
from loguru import logger


class MultiCompositionDataset(Dataset):

    def __init__(self, config: dict, is_train=False):
        self.data_path = config['data_path']
        self.sub_datasets = config['sub_datasets']
        self.input_img_num = config['input_img_num']
        self.mode = 'training' if is_train else 'testing'
        self.datas = OrderedDict()

        # 加载数据集
        for sub_dataset in self.sub_datasets:  # 遍历所有的子数据集
            datas = glob.glob(os.path.join(self.data_path, sub_dataset, self.mode, '*'))
            pattern = r'^\d{4,5}$'  # 匹配仅由四位或五位数字组成的字符串
            for data in sorted(datas):
                data_idx = data.split('/')[-1]
                if bool(re.match(pattern, data_idx)):
                    img_lists = glob.glob(os.path.join(data, '*.jpg'))
                    if len(img_lists) < self.input_img_num:
                        continue
                    data_key = '/'.join(data.split('/')[-3:])
                    self.datas[data_key] = {}
                    self.datas[data_key]['path'] = data
                    warp_lists = glob.glob(os.path.join(data, 'warp', '*.jpg'))
                    self.datas[data_key]['warp'] = warp_lists
                    self.datas[data_key]['warp'].sort()
                    mask_lists = glob.glob(os.path.join(data, 'mask', '*.jpg'))
                    self.datas[data_key]['mask'] = mask_lists
                    self.datas[data_key]['mask'].sort()
        self.data_keys = list(self.datas.keys())
        logger.info(self.data_keys)

    def __getitem__(self, index):

        warp_tensors, mask_tensors = [], []
        for i in range(self.input_img_num):
            warp_img = cv2.imread(self.datas[self.data_keys[index]]['warp'][i])
            warp_img = warp_img.astype(dtype=np.float32)
            warp_img = (warp_img / 127.5) - 1.0  # 像素值从 0~255 转换到 -1~1
            warp_img = np.transpose(warp_img, [2, 0, 1])
            warp_tensor = torch.tensor(warp_img)
            warp_tensors.append(warp_tensor)
            mask_img = cv2.imread(self.datas[self.data_keys[index]]['mask'][i])
            mask_img = mask_img.astype(dtype=np.float32)
            mask_img = np.expand_dims(mask_img[:,:,0], 2) / 255
            mask_img = np.transpose(mask_img, [2, 0, 1])
            mask_tensor = torch.tensor(mask_img)
            mask_tensors.append(mask_tensor)

        return (warp_tensors, mask_tensors)
    
    def __len__(self):
        return len(self.datas.keys())
    
    def get_path(self, index):
        return self.datas[self.data_keys[index]]['path']
    


    