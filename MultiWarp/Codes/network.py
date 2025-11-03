import os
import sys
sys.path.append(os.path.dirname(__file__))

import torch
import torch.nn as nn
import utils.torch_DLT as torch_DLT
import utils.torch_homo_transform as torch_homo_transform
import utils.torch_tps_transform as torch_tps_transform
from utils.utils import *
import ssl
import torch.nn.functional as F
import cv2
import numpy as np
import torchvision.models as models
from loguru import logger
import copy

import torchvision.transforms as T
resize_512 = T.Resize((512,512))

import grid_res
grid_h = grid_res.GRID_H
grid_w = grid_res.GRID_W


# 多图拼接时，确定两两相邻图像中参考图像和目标图像的索引
def cal_ref_tar_ids(input_img_num: int):
    middle_img_idx = input_img_num // 2  # 中间图像的下标
    ref_ids, tar_ids = [], []
    for i in range(input_img_num):  # 确定参考图像和目标图像索引
        if (i == middle_img_idx):  # 中间图像不参与计算
            continue
        elif (i < middle_img_idx):
            ref, tar = i + 1, i
        elif (i > middle_img_idx):
            ref, tar = i - 1, i
        ref_ids.append(ref)
        tar_ids.append(tar)

    return middle_img_idx, ref_ids, tar_ids


# 对rigid_mesh应用全局单应矩阵变换
def H2Mesh(H, rigid_mesh):

    H_inv = torch.inverse(H)
    ori_pt = rigid_mesh.reshape(rigid_mesh.size()[0], -1, 2)
    ones = torch.ones(rigid_mesh.size()[0], (grid_h+1)*(grid_w+1),1)
    if torch.cuda.is_available():
        ori_pt = ori_pt.cuda()
        ones = ones.cuda()

    ori_pt = torch.cat((ori_pt, ones), 2) # bs*(grid_h+1)*(grid_w+1)*3
    tar_pt = torch.matmul(H_inv, ori_pt.permute(0,2,1)) # bs*3*(grid_h+1)*(grid_w+1)

    mesh_x = torch.unsqueeze(tar_pt[:,0,:]/tar_pt[:,2,:], 2)
    mesh_y = torch.unsqueeze(tar_pt[:,1,:]/tar_pt[:,2,:], 2)
    mesh = torch.cat((mesh_x, mesh_y), 2).reshape([rigid_mesh.size()[0], grid_h+1, grid_w+1, 2])

    return mesh

# get rigid mesh
def get_rigid_mesh(batch_size, height, width):

    ww = torch.matmul(torch.ones([grid_h+1, 1]), torch.unsqueeze(torch.linspace(0., float(width), grid_w+1), 0))
    hh = torch.matmul(torch.unsqueeze(torch.linspace(0.0, float(height), grid_h+1), 1), torch.ones([1, grid_w+1]))
    if torch.cuda.is_available():
        ww = ww.cuda()
        hh = hh.cuda()

    ori_pt = torch.cat((ww.unsqueeze(2), hh.unsqueeze(2)),2) # (grid_h+1)*(grid_w+1)*2
    ori_pt = ori_pt.unsqueeze(0).expand(batch_size, -1, -1, -1)

    return ori_pt

# normalize mesh from -1 ~ 1
def get_norm_mesh(mesh, height, width):
    batch_size = mesh.size()[0]
    mesh_w = mesh[...,0]*2./float(width) - 1.
    mesh_h = mesh[...,1]*2./float(height) - 1.
    norm_mesh = torch.stack([mesh_w, mesh_h], 3) # bs*(grid_h+1)*(grid_w+1)*2

    return norm_mesh.reshape([batch_size, -1, 2]) # bs*-1*2

# 训练过程中进行数据增广，包括随机亮度调整、随机颜色调整、随机裁剪，在CUDA上计算
def train_data_aug(input_tensors):
    for i in range(len(input_tensors)):  # 亮度、色彩、裁剪
        # 随机亮度调整
        random_brightness = torch.randn(1).uniform_(0.7,1.3).cuda()
        input_tensors[i] = input_tensors[i] * random_brightness
        # 随机颜色调整
        white = torch.ones([input_tensors[i].size()[0], input_tensors[i].size()[2], input_tensors[i].size()[3]]).cuda()        
        random_colors = torch.randn(3).uniform_(0.7,1.3)
        color_image = torch.stack([white * random_colors[i] for i in range(3)], axis=1)
        input_tensors[i] = input_tensors[i] * color_image
        # 裁剪约束
        input_tensors[i] = torch.clamp(input_tensors[i], -1, 1)

    return input_tensors

# for multi train.py / test.py
def build_model(net, input_tensors, input_mask_tensors, is_training=True, use_train_data_aug=True):
    batch_size, _, img_h, img_w = input_tensors[0].size()
    out_dicts = []  # 存储输出结果
    out_dict = {}  # 存储输出结果

    # network
    if (is_training and use_train_data_aug):
        input_tensors = train_data_aug(input_tensors)
    _, ref_ids, tar_ids = cal_ref_tar_ids(len(input_tensors))
    H_motions, mesh_motions = net(input_tensors, input_mask_tensors)

    for i, (ref, tar) in enumerate(zip(ref_ids, tar_ids)):
        H = H_motion_2_H(H_motions[i], batch_size, img_w, img_h)

        H_mat = H_2_H_mat(H, batch_size, img_w, img_h)

        mask = torch.ones_like(input_tensors[tar])
        if torch.cuda.is_available():
            mask = mask.cuda()
        H_output = torch_homo_transform.transformer(torch.cat((input_tensors[tar], input_mask_tensors[tar]), 1), H_mat, (img_h, img_w))

        H_inv_mat = H_2_H_mat(torch.inverse(H), batch_size, img_w, img_h)
        H_output_inv = torch_homo_transform.transformer(torch.cat((input_tensors[ref], input_mask_tensors[ref]), 1), H_inv_mat, (img_h, img_w))

        rigid_mesh = get_rigid_mesh(batch_size, img_h, img_w)
        ini_mesh = H2Mesh(H, rigid_mesh)
        mesh = ini_mesh + mesh_motions[i]

        norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
        norm_mesh = get_norm_mesh(mesh, img_h, img_w)

        tps_output = torch_tps_transform.transformer(torch.cat((input_tensors[tar], input_mask_tensors[tar]), 1), norm_mesh, norm_rigid_mesh, (img_h, img_w))
        tps_warp = tps_output[:,0:3,...]
        tps_warp_mask = tps_output[:,3:6,...]

        # calculate the overlapping regions to apply shape-preserving constraints
        overlap = torch_tps_transform.transformer(tps_warp_mask, norm_rigid_mesh, norm_mesh, (img_h, img_w))
        overlap = overlap.permute(0, 2, 3, 1).unfold(1, int(img_h/grid_h), int(img_h/grid_h)).unfold(2, int(img_w/grid_w), int(img_w/grid_w))
        overlap = torch.mean(overlap.reshape(batch_size, grid_h, grid_w, -1), 3)
        overlap_one = torch.ones_like(overlap)
        overlap_zero = torch.zeros_like(overlap)
        overlap = torch.where(overlap<0.9, overlap_one, overlap_zero)

        out_dict.update(success=True, H_output=H_output, H_output_inv = H_output_inv, tps_warp = tps_warp, tps_warp_mask = tps_warp_mask, mesh1 = rigid_mesh, mesh2 = mesh, overlap = overlap)
        if is_training:  # 训练时用deepcopy报错，且只有两张图故不用深拷贝
            out_dicts.append(out_dict)
        else:
            out_dicts.append(copy.deepcopy(out_dict))

    return out_dicts, ref_ids, tar_ids


# for test_other.py
def build_new_ft_model(net, input1_tensor, input2_tensor):
    batch_size, _, img_h, img_w = input1_tensor.size()

    H_motion, mesh_motion = net(input1_tensor, input2_tensor)

    #H_motion = torch.stack([H_motion[...,0]*img_w/512, H_motion[...,1]*img_h/512], 2)
    #mesh_motion = torch.stack([mesh_motion[...,0]*img_w/512, mesh_motion[...,1]*img_h/512], 3)

    # initialize the source points bs x 4 x 2
    src_p = torch.tensor([[0., 0.], [img_w, 0.], [0., img_h], [img_w, img_h]])
    if torch.cuda.is_available():
        src_p = src_p.cuda()
    src_p = src_p.unsqueeze(0).expand(batch_size, -1, -1)
    # target points
    dst_p = src_p + H_motion
    # solve homo using DLT
    H = torch_DLT.tensor_DLT(src_p, dst_p)


    rigid_mesh = get_rigid_mesh(batch_size, img_h, img_w)
    ini_mesh = H2Mesh(H, rigid_mesh)
    mesh = ini_mesh + mesh_motion

    norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
    norm_mesh = get_norm_mesh(mesh, img_h, img_w)

    mask = torch.ones_like(input2_tensor)
    if torch.cuda.is_available():
        mask = mask.cuda()
    output_tps = torch_tps_transform.transformer(torch.cat((input2_tensor, mask), 1), norm_mesh, norm_rigid_mesh, (img_h, img_w))
    warp_mesh = output_tps[:,0:3,...]
    warp_mesh_mask = output_tps[:,3:6,...]


    out_dict = {}
    out_dict.update(warp_mesh = warp_mesh, warp_mesh_mask = warp_mesh_mask, rigid_mesh = rigid_mesh, mesh = mesh)


    return out_dict

# for test_other.py
def get_stitched_result(input1_tensor, input2_tensor, rigid_mesh, mesh):
    batch_size, _, img_h, img_w = input1_tensor.size()

    rigid_mesh = torch.stack([rigid_mesh[...,0]*img_w/512, rigid_mesh[...,1]*img_h/512], 3)
    mesh = torch.stack([mesh[...,0]*img_w/512, mesh[...,1]*img_h/512], 3)

    ######################################
    width_max = torch.max(mesh[...,0])
    width_max = torch.maximum(torch.tensor(img_w).cuda(), width_max)
    width_min = torch.min(mesh[...,0])
    width_min = torch.minimum(torch.tensor(0).cuda(), width_min)
    height_max = torch.max(mesh[...,1])
    height_max = torch.maximum(torch.tensor(img_h).cuda(), height_max)
    height_min = torch.min(mesh[...,1])
    height_min = torch.minimum(torch.tensor(0).cuda(), height_min)

    out_width = width_max - width_min
    out_height = height_max - height_min
    print(out_width)
    print(out_height)

    warp1 = torch.zeros([batch_size, 3, out_height.int(), out_width.int()]).cuda()
    warp1[:,:, int(torch.abs(height_min)):int(torch.abs(height_min))+img_h,  int(torch.abs(width_min)):int(torch.abs(width_min))+img_w] = (input1_tensor+1)*127.5

    mask1 = torch.zeros([batch_size, 3, out_height.int(), out_width.int()]).cuda()
    mask1[:,:, int(torch.abs(height_min)):int(torch.abs(height_min))+img_h,  int(torch.abs(width_min)):int(torch.abs(width_min))+img_w] = 255

    mask = torch.ones_like(input2_tensor)
    if torch.cuda.is_available():
        mask = mask.cuda()

    # get warped img2
    mesh_trans = torch.stack([mesh[...,0]-width_min, mesh[...,1]-height_min], 3)
    norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
    norm_mesh = get_norm_mesh(mesh_trans, out_height, out_width)

    stitch_tps_out = torch_tps_transform.transformer(torch.cat([input2_tensor+1, mask], 1), norm_mesh, norm_rigid_mesh, (out_height.int(), out_width.int()))
    warp2 = stitch_tps_out[:,0:3,:,:]*127.5
    mask2 = stitch_tps_out[:,3:6,:,:]*255

    stitched = warp1*(warp1/(warp1+warp2+1e-6)) + warp2*(warp2/(warp1+warp2+1e-6))

    stitched_mesh = draw_mesh_on_warp(stitched[0].cpu().detach().numpy().transpose(1,2,0), mesh_trans[0].cpu().detach().numpy())

    out_dict = {}
    out_dict.update(warp1 = warp1, mask1 = mask1, warp2 = warp2, mask2 = mask2, stitched = stitched, stitched_mesh = stitched_mesh)

    return out_dict


# for multi test_output.py:
def build_output_model(net, input_tensors, input_mask_tensors):
    batch_size, _, img_h, img_w = input_tensors[0].size()
    out_dict = {}

    common_ref, ref_ids, tar_ids = cal_ref_tar_ids(len(input_tensors))
    H_motions, mesh_motions = net(input_tensors, input_mask_tensors)
 
    # 确定拼接结果的画布尺寸
    width_max = torch.tensor(img_w).cuda()
    width_min = torch.tensor(0).cuda()
    height_max = torch.tensor(img_h).cuda()
    height_min = torch.tensor(0).cuda()

    Hs = []
    for i in range(len(H_motions)):
        H_motions[i] = torch.stack([H_motions[i][...,0]*img_w/512, H_motions[i][...,1]*img_h/512], 2)  # H_motion[...,0]为第0列，H_motion[...,1]为第1列，单独取出来缩放后再堆叠出去
        mesh_motions[i] = torch.stack([mesh_motions[i][...,0]*img_w/512, mesh_motions[i][...,1]*img_h/512], 3)

        H = H_motion_2_H(H_motions[i], batch_size, img_w, img_h)
        Hs.append(H)

    meshes = []
    for i, (ref, tar) in enumerate(zip(ref_ids, tar_ids)):
        # 单应矩阵递推，与中央图像不相邻的图像，运动需要进行叠加  TODO: 目前仅适用小于等于5张图像
        if (ref < common_ref):
            Hs[i] = Hs[i] @ Hs[i+1]
            mesh_motions[i] += mesh_motions[i+1]
        elif (ref > common_ref):
            Hs[i] = Hs[i] @ Hs[i-1]
            mesh_motions[i] += mesh_motions[i-1]

        rigid_mesh = get_rigid_mesh(batch_size, img_h, img_w)  # 划分网格，1*13*13*2的四维向量
        ini_mesh = H2Mesh(Hs[i], rigid_mesh)  # 应用全局单应变换
        mesh = ini_mesh + mesh_motions[i]  # 叠加每个网格顶点的运动
        width_max = torch.maximum(torch.max(mesh[...,0]), width_max)
        width_min = torch.minimum(torch.min(mesh[...,0]), width_min)
        height_max = torch.maximum(torch.max(mesh[...,1]), height_max)
        height_min = torch.minimum(torch.min(mesh[...,1]), height_min)
        meshes.append(mesh)

    out_width = width_max - width_min
    out_height = height_max - height_min
    print(f"out_width: {out_width}, out_height: {out_height}")
    if (out_height > 2000 or out_width > 4000):  # 拼接失败处理
        out_dict.update(success=False)
        return out_dict

    # 准备输出结果
    final_warps = [None] * len(input_tensors)
    final_warp_masks = [None] * len(input_tensors)
    final_meshes = [None] * len(input_tensors)
    
    # 处理公共参考图像，不进行变形，只应用缩放和平移矩阵
    rigid_mesh = get_rigid_mesh(batch_size, img_h, img_w)  # 划分网格，1*13*13*2的四维向量
    M_tensor = torch.tensor([[out_width / 2.0, 0., out_width / 2.0],
                      [0., out_height / 2.0, out_height / 2.0],
                      [0., 0., 1.]])
    N_tensor = torch.tensor([[img_w / 2.0, 0., img_w / 2.0],
                      [0., img_h / 2.0, img_h / 2.0],
                      [0., 0., 1.]])
    if torch.cuda.is_available():
        M_tensor = M_tensor.cuda()
        N_tensor = N_tensor.cuda()
    N_tensor_inv = torch.inverse(N_tensor)

    I_ = torch.tensor([[1., 0., width_min],
                      [0., 1., height_min],
                      [0., 0., 1.]])#.unsqueeze(0)
    mask = torch.ones_like(input_tensors[1])
    if torch.cuda.is_available():
        I_ = I_.cuda()
        mask = mask.cuda()
    I_mat = torch.matmul(torch.matmul(N_tensor_inv, I_), M_tensor).unsqueeze(0)

    ref_output = torch_homo_transform.transformer(torch.cat((input_tensors[common_ref]+1, input_mask_tensors[common_ref]), 1), I_mat, (out_height.int(), out_width.int()))
    final_warps[common_ref]=ref_output[:, 0:3, ...]-1
    final_warp_masks[common_ref] = ref_output[:, 3:6, ...]

    # 计算公共参考图像的 Mesh 网格顶点偏移量
    channel = final_warp_masks[common_ref][0, 0, :, :]  # 选择处理的通道，这里选择第一个通道
    ones_y, ones_x = torch.where(channel == 1)  # 使用torch.where找到所有1的位置
    final_meshes[common_ref] = torch.stack([rigid_mesh[...,0]+torch.min(ones_x), rigid_mesh[...,1]+torch.min(ones_y)], 3)

    torch.cuda.empty_cache()

    # 处理其他目标图像，应用网格和TPS变形
    for i, (ref, tar) in enumerate(zip(ref_ids, tar_ids)):
        mesh_trans = torch.stack([meshes[i][...,0]-width_min, meshes[i][...,1]-height_min], 3)
        norm_rigid_mesh = get_norm_mesh(rigid_mesh, img_h, img_w)
        norm_mesh = get_norm_mesh(mesh_trans, out_height, out_width)
        tps_output = torch_tps_transform.transformer(torch.cat([input_tensors[tar]+1, input_mask_tensors[tar]],1), norm_mesh, norm_rigid_mesh, (out_height.int(), out_width.int()))
        final_warps[tar]=tps_output[:, 0:3, ...]-1
        final_warp_masks[tar] = tps_output[:, 3:6, ...]
        final_meshes[tar] = mesh_trans

    # 输出结果
    out_dict.update(success=True, final_warps=final_warps, final_warp_masks=final_warp_masks, final_meshes=final_meshes)
    return out_dict



# define and forward
class MultiWarpNetwork(nn.Module):

    # 网络由两部分组成：regressNet1和regressNet2，每个部分又分为卷积部分(part1)和全连接部分(part2)
    def __init__(self, input_img_num: int):
        super(MultiWarpNetwork, self).__init__()
        self.input_img_num = input_img_num
        self.middle_img_idx, self.ref_ids, self.tar_ids = cal_ref_tar_ids(input_img_num)

        self.regressNet1_part1 = nn.Sequential(  # 卷积神经网络部分，提取特征
            nn.Conv2d(2, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        self.regressNet1_part2 = nn.Sequential(  # 全连接网络部分，从提取的特征中学习如何进行最终的预测或回归任务
            nn.Linear(in_features=4096, out_features=4096, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=4096, out_features=1024, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=1024, out_features=8, bias=True)
        )


        self.regressNet2_part1 = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        self.regressNet2_part2 = nn.Sequential(
            nn.Linear(in_features=8192, out_features=4096, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=4096, out_features=2048, bias=True),
            nn.ReLU(inplace=True),

            nn.Linear(in_features=2048, out_features=(grid_w+1)*(grid_h+1)*2, bias=True)

        )

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        ssl._create_default_https_context = ssl._create_unverified_context  # 解决SSL证书验证问题的临时方案，确保下载预训练模型时不会因SSL验证失败而中断
        resnet50_model = models.resnet.resnet50(pretrained=True)  # 加载预训练的ResNet50模型，作为特征提取的基础
        if torch.cuda.is_available():
            resnet50_model = resnet50_model.cuda()
        
        # 从ResNet50模型中获取特定阶段的特征图提取器
        self.feature_extractor_stage1, self.feature_extractor_stage2 = self.get_res50_FeatureMap(resnet50_model)
        #-----------------------------------------

    # 从预训练的ResNet50模型中提取特定的特征层，用于构建两个独立的特征提取器
    def get_res50_FeatureMap(self, resnet50_model):

        layers_list = []

        layers_list.append(resnet50_model.conv1)
        layers_list.append(resnet50_model.bn1)
        layers_list.append(resnet50_model.relu)
        layers_list.append(resnet50_model.maxpool)
        layers_list.append(resnet50_model.layer1)
        layers_list.append(resnet50_model.layer2)

        # 较低级特征提取
        feature_extractor_stage1 = nn.Sequential(*layers_list)

        # 较高级特征提取
        feature_extractor_stage2 = nn.Sequential(resnet50_model.layer3)

        #layers_list.append(resnet50_model.layer3)

        return feature_extractor_stage1, feature_extractor_stage2

    # multi forward
    def forward(self, input_tensors, input_mask_tensors):
        batch_size, _, img_h, img_w = input_tensors[0].size()

        # 提取所有输入图像的特征
        features_64, features_32 = [], []
        for i in range(self.input_img_num):
            input_tensor_masked = input_tensors[i] * input_mask_tensors[i]  # 将输入图像与对应的掩码相乘，实现掩码功能
            feature_64 = self.feature_extractor_stage1(input_tensor_masked)
            mask_64 = F.interpolate(input_mask_tensors[i], size=(feature_64.size(2), feature_64.size(3)), mode='bilinear', align_corners=False)  # 调整掩码尺寸以匹配特征图尺寸
            feature_64_masked = feature_64 * mask_64[:,0,:,:].unsqueeze(1)  # 将特征图与掩码相乘，实现掩码功能
            feature_32 = self.feature_extractor_stage2(feature_64_masked)
            mask_32 = F.interpolate(input_mask_tensors[i], size=(feature_32.size(2), feature_32.size(3)), mode='bilinear', align_corners=False)  # 调整掩码尺寸以匹配特征图尺寸
            feature_32_masked = feature_32 * mask_32[:,0,:,:].unsqueeze(1)  # 将特征图与掩码相乘，实现掩码功能
            features_64.append(feature_64_masked)
            features_32.append(feature_32_masked)
            # save_feature_map_plt(features_64[i], f'img_{i}_feature_64', False)
            # save_feature_map_plt(features_32[i], f'img_{i}_feature_32', False)
        
        out_H_motions, out_mesh_motions = [], []
        for i, (ref, tar) in enumerate(zip(self.ref_ids, self.tar_ids)):  # 轮流计算左右相邻的两张图之间的 H_motion 和 Mesh_motion
            ######### stage 1
            correlation_32 = self.CCL(features_32[ref], features_32[tar])
            temp_1 = self.regressNet1_part1(correlation_32)
            temp_1 = temp_1.view(temp_1.size()[0], -1)  # 转换为二维张量，第一维是batch_size，第二维展平成一个长向量，准备将数据输入到全连接层
            offset_1 = self.regressNet1_part2(temp_1)  # offset_1为输出的H_motion，形状 (bs, 8)
            H_motion = offset_1.reshape(-1, 4, 2)  # 三维张量，形状 (bs, 4, 2)
            # offset_1 = self.regressNet1_part2(temp_1)  # 形状 (bs, 2) 的二维张量
            # H_motion = offset_1.repeat(1, 4, 1)  # 将原始数据在第二维上重复4次，得到形状 (bs, 4, 2) 的三维张量  
            
            out_H_motions.append(H_motion)

            H = H_motion_2_H(H_motion, batch_size, img_w, img_h, scale_divisor=8)

            H_mat = H_2_H_mat(H, batch_size, img_w, img_h, scale_divisor=8)

            warp_feature_64_tar = torch_homo_transform.transformer(features_64[tar], H_mat, (int(img_h/8), int(img_w/8)))

            ######### stage 2
            correlation_64 = self.CCL(features_64[ref], warp_feature_64_tar)
            temp_2 = self.regressNet2_part1(correlation_64)
            temp_2 = temp_2.view(temp_2.size()[0], -1)
            offset_2 = self.regressNet2_part2(temp_2)  # offset_为输出的Mesh_motion，形状 (bs, (grid_h+1)*(grid_w+1)*2)
            mesh_motion = offset_2.reshape(-1, grid_h+1, grid_w+1, 2)
            out_mesh_motions.append(mesh_motion)

        return out_H_motions, out_mesh_motions


    def extract_patches(self, x, kernel=3, stride=1):
        if kernel != 1:
            x = nn.ZeroPad2d(1)(x)
        x = x.permute(0, 2, 3, 1)
        all_patches = x.unfold(1, kernel, stride).unfold(2, kernel, stride)
        return all_patches


    def CCL(self, feature_1, feature_2):
        bs, c, h, w = feature_1.size()

        norm_feature_1 = F.normalize(feature_1, p=2, dim=1)
        norm_feature_2 = F.normalize(feature_2, p=2, dim=1)
        #print(norm_feature_2.size())

        patches = self.extract_patches(norm_feature_2)
        if torch.cuda.is_available():
            patches = patches.cuda()

        matching_filters  = patches.reshape((patches.size()[0], -1, patches.size()[3], patches.size()[4], patches.size()[5]))

        match_vol = []
        for i in range(bs):
            single_match = F.conv2d(norm_feature_1[i].unsqueeze(0), matching_filters[i], padding=1)
            match_vol.append(single_match)

        match_vol = torch.cat(match_vol, 0)
        #print(match_vol .size())

        # scale softmax
        softmax_scale = 10
        match_vol = F.softmax(match_vol*softmax_scale,1)

        channel = match_vol.size()[1]

        h_one = torch.linspace(0, h-1, h)
        one1w = torch.ones(1, w)
        if torch.cuda.is_available():
            h_one = h_one.cuda()
            one1w = one1w.cuda()
        h_one = torch.matmul(h_one.unsqueeze(1), one1w)
        h_one = h_one.unsqueeze(0).unsqueeze(0).expand(bs, channel, -1, -1)

        w_one = torch.linspace(0, w-1, w)
        oneh1 = torch.ones(h, 1)
        if torch.cuda.is_available():
            w_one = w_one.cuda()
            oneh1 = oneh1.cuda()
        w_one = torch.matmul(oneh1, w_one.unsqueeze(0))
        w_one = w_one.unsqueeze(0).unsqueeze(0).expand(bs, channel, -1, -1)

        c_one = torch.linspace(0, channel-1, channel)
        if torch.cuda.is_available():
            c_one = c_one.cuda()
        c_one = c_one.unsqueeze(0).unsqueeze(2).unsqueeze(3).expand(bs, -1, h, w)

        flow_h = match_vol*(c_one//w - h_one)
        flow_h = torch.sum(flow_h, dim=1, keepdim=True)
        flow_w = match_vol*(c_one%w - w_one)
        flow_w = torch.sum(flow_w, dim=1, keepdim=True)

        feature_flow = torch.cat([flow_w, flow_h], 1)
        #print(flow.size())

        return feature_flow
