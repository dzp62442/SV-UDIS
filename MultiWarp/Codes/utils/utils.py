import os
import sys
import numpy as np
import cv2
import imageio
import torch
import torch.nn as nn
import utils.torch_DLT as torch_DLT
import scipy
import matplotlib.pyplot as plt
import random

import grid_res
grid_h = grid_res.GRID_H
grid_w = grid_res.GRID_W


#! -------------------------------- H matrix utils --------------------------------

def H_motion_2_H(H_motion, batch_size, img_w, img_h, scale_divisor=1):
    """
    将 (bs,4,2) 的 H_motion 转换为 (bs,3,3) 的 H 矩阵。

    Args:
        H_motion (Tensor): (bs,4,2) 的 H_motion 矩阵。
        batch_size (int): 批处理大小，表示同时处理的图像数量。
        img_w (int): 图像的宽度。
        img_h (int): 图像的高度。
        scale_divisor (int): 图像尺寸的缩放系数，位于分母。

    Returns:
        H (Tensor): (bs,3,3) 的 H 矩阵。
    """

    src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]])  # 完整图像左上右上左下右下四个顶点
    if torch.cuda.is_available():
        src_p = src_p.cuda()
    src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)  # 转换成三维，形状bs*4*2
    dst_p = src_p + H_motion  # 四个图像顶点的全局运动
    # solve homo using DLT
    H = torch_DLT.tensor_DLT(src_p/scale_divisor, dst_p/scale_divisor)  # 通过DLT求解H矩阵，3维张量，形状1*3*3，最后一个元素为1

    return H

def H_2_H_mat(H, batch_size, img_w, img_h, scale_divisor=1):
    """
    应用仿射变换 M 将 (bs,3,3) 的 H 转换为形状相同的 H_mat 矩阵，确保变换后的图像与原始图像正确对齐。\n
    H_mat = torch.matmul(torch.matmul(M_tile_inv, H), M_tile)

    Args:
        H (Tensor): (bs,3,3) 的 H 矩阵。
        batch_size (int): 批处理大小，表示同时处理的图像数量。
        img_w (int): 图像的宽度。
        img_h (int): 图像的高度。
        scale_divisor (int): 图像尺寸的缩放系数，位于分母。

    Returns:
        H_mat (Tensor): (bs,3,3) 的 H_mat 矩阵。
    """

    # 仿射变换矩阵M，将图像的宽和高分别缩小到原来的 1/scale_divisor，并将图像中心移动到原点
    M_tensor = torch.tensor([[img_w/scale_divisor/2.0, 0., img_w/scale_divisor/2.0],
                [0., img_h/scale_divisor/2.0, img_h/scale_divisor/2.0],
                [0., 0., 1.]])
    if torch.cuda.is_available():
        M_tensor = M_tensor.cuda()

    # 首先，通过M_tile_inv将原始坐标变换到计算H时所使用的统一缩放和平移坐标系。
    # 然后，应用单应性变换H，实现图像间的透视变换。
    # 最后，通过M_tile将变换结果转换回原始图像坐标系，使得变换后的图像能够正确地对齐到原始图像的坐标系统中
    M_tile = M_tensor.unsqueeze(0).expand(batch_size, -1, -1)
    M_tensor_inv = torch.inverse(M_tensor)
    M_tile_inv = M_tensor_inv.unsqueeze(0).expand(batch_size, -1, -1)
    H_mat = torch.matmul(torch.matmul(M_tile_inv, H), M_tile)

    return H_mat

#! -------------------------------- Visualization --------------------------------

def draw_mesh_on_warp(warp, mesh):
    """
    在变形后图像上绘制网格

    Args:
        warp (ndarray): (h, w, 3) 的变形后图像。
        mesh (ndarray): (grid_h+1, grid_w+1, 2) 的网格。

    Returns:
        warp (ndarray): (h, w, 3) 的变形后图像。
    """

    warp = np.ascontiguousarray(warp)

    point_color = (0, 255, 0) # BGR
    thickness = 2
    lineType = 8

    num = 1
    for i in range(grid_h+1):
        for j in range(grid_w+1):

            num = num + 1
            if j == grid_w and i == grid_h:
                continue
            elif j == grid_w:
                cv2.line(warp, (int(mesh[i,j,0]), int(mesh[i,j,1])), (int(mesh[i+1,j,0]), int(mesh[i+1,j,1])), point_color, thickness, lineType)
            elif i == grid_h:
                cv2.line(warp, (int(mesh[i,j,0]), int(mesh[i,j,1])), (int(mesh[i,j+1,0]), int(mesh[i,j+1,1])), point_color, thickness, lineType)
            else :
                cv2.line(warp, (int(mesh[i,j,0]), int(mesh[i,j,1])), (int(mesh[i+1,j,0]), int(mesh[i+1,j,1])), point_color, thickness, lineType)
                cv2.line(warp, (int(mesh[i,j,0]), int(mesh[i,j,1])), (int(mesh[i,j+1,0]), int(mesh[i,j+1,1])), point_color, thickness, lineType)

    return warp


def save_feature_map_cv(feature_map, filename='feature_map', merge_method='mean'):
    """
    使用 OpenCV 将特征图保存为图像文件，合并所有通道
    """
    feature_map_np = feature_map.detach().cpu().numpy()
    if merge_method == 'mean':
        merged_feature_map = np.mean(feature_map_np[0], axis=0)
    elif merge_method == 'max':
        merged_feature_map = np.max(feature_map_np[0], axis=0)
    else: 
        raise ValueError(f'Unknown merge method: {merge_method}')

    # 归一化特征图到 0-255 范围
    feature = merged_feature_map
    feature = (feature - feature.min()) / (feature.max() - feature.min()) * 255
    feature = feature.astype(np.uint8)

    # 保存为图像文件
    cv2.imwrite(f'{filename}.png', feature)


def save_feature_map_plt(feature_map, filename='feature_map', random=True):
    """
    使用 PLT 将特征图保存为图像文件，通过 subplot 将特征图的部分通道显示在一张图像上
    """

    def random_num(size,end):  #定义函数，随机从0-end的一个序列中抽取size个不同的数
        range_ls=[i for i in range(end)]
        num_ls=[]
        for i in range(size):
            num=random.choice(range_ls)
            range_ls.remove(num)
            num_ls.append(num)
        return num_ls

    feature_map = feature_map.squeeze(0)
    feature_map = feature_map.cpu().numpy()
    feature_map_num = feature_map.shape[0]
    row_num = 7  # 一行显示的特征图数量
    if random:  #随机选取row_num*row_num个通道的特征图
        channel_ids = random_num(row_num*row_num, feature_map_num)  
    else:  #顺序选取row_num*row_num个通道的特征图
        channel_ids = range(row_num*row_num)
    plt.figure()
    for index, channel in enumerate(channel_ids):
        plt.subplot(row_num, row_num, index+1)
        plt.imshow(feature_map[channel], cmap='gray')
        plt.axis('off')
    plt.savefig(filename, dpi=300)

def save_img_tensor_plt(img, filename='img'):
    """
    使用 PLT 将图像保存为图像文件，通过 subplot 将图像的所有通道显示在一张图像上
    """

    img = img.squeeze(0)
    img = img.cpu().numpy()
    row_num = img.shape[0]  # 一行显示的图像通道数量
    plt.figure()
    for channel in range(row_num):
        plt.subplot(1, row_num, channel+1)
        plt.imshow(img[channel], cmap='gray')
        plt.axis('off')
    plt.savefig(filename, dpi=300)


def create_gif(image_list, gif_name, duration=0.35):
    frames = []
    for image_name in image_list:
        frames.append(image_name)
    imageio.mimsave(gif_name, frames, 'GIF', duration=0.5)
    return


#! -------------------------------- Process Files --------------------------------

def ignore_pycache(_, filenames):  # 忽略所有名为 __pycache__ 的文件夹
    return [filename for filename in filenames if filename == '__pycache__']