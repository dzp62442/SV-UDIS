import torch
import torch.nn as nn
import torch.nn.functional as F

import grid_res
grid_h = grid_res.GRID_H
grid_w = grid_res.GRID_W


def l_num_loss(img1, img2, l_num=1):
    return torch.mean(torch.abs((img1 - img2)**l_num))


#!! --------------------------------------------------- 论文中的 alignment 项 ---------------------------------------------------

# for train.py
def cal_alignment_loss(input1, input2, H_output, H_output_inv, tps_warp, tps_warp_mask):
    """
    论文中的 alignment 项，计算重叠区域的对齐损失。
    包括三个部分，其中前两部分权重系数相同。

    """
    
    batch_size, _, img_h, img_w = input1.size()

    # part one: sym homo loss with color balance
    delta1 = ( torch.sum(H_output[:,0:3,:,:], [2,3])  -   torch.sum(input1*H_output[:,3:6,:,:], [2,3]) ) /  torch.sum(H_output[:,3:6,:,:], [2,3])
    input1_balance = input1 + delta1.unsqueeze(2).unsqueeze(3).expand(-1, -1, img_h, img_w)

    delta2 = ( torch.sum(H_output_inv[:,0:3,:,:], [2,3])  -   torch.sum(input2*H_output_inv[:,3:6,:,:], [2,3]) ) /  torch.sum(H_output_inv[:,3:6,:,:], [2,3])
    input2_balance = input2 + delta2.unsqueeze(2).unsqueeze(3).expand(-1, -1, img_h, img_w)

    alignment_loss_1 = l_num_loss(input1_balance*H_output[:,3:6,:,:], H_output[:,0:3,:,:], 1)
    alignment_loss_2 = l_num_loss(input2_balance*H_output_inv[:,3:6,:,:], H_output_inv[:,0:3,:,:], 1)

    # part two: tps loss with color balance
    delta3 = ( torch.sum(tps_warp, [2,3])  -   torch.sum(input1*tps_warp_mask, [2,3]) ) /  torch.sum(tps_warp_mask, [2,3])
    input1_newbalance = input1 + delta3.unsqueeze(2).unsqueeze(3).expand(-1, -1, img_h, img_w)

    alignment_loss_3 = l_num_loss(input1_newbalance*tps_warp_mask, tps_warp, 1)


    alignment_loss = (3. * alignment_loss_1) + (3. * alignment_loss_2) + (1. * alignment_loss_3)

    return alignment_loss

# for test_other.py
def cal_lp_loss2(input1, tps_warp, tps_warp_mask):
    batch_size, _, img_h, img_w = input1.size()

    delta3 = ( torch.sum(tps_warp, [2,3])  -   torch.sum(input1*tps_warp_mask, [2,3]) ) /  torch.sum(tps_warp_mask, [2,3])
    input1_newbalance = input1 + delta3.unsqueeze(2).unsqueeze(3).expand(-1, -1, img_h, img_w)

    lp_loss_2 = l_num_loss(input1_newbalance*tps_warp_mask, tps_warp, 1)
    lp_loss =  1. * lp_loss_2

    return lp_loss


#!! --------------------------------------------------- 论文中的 distortion 项 ---------------------------------------------------

# for train.py
def cal_distortion_loss(overlap, mesh):
    """
    论文中的 distortion 项，用于保持网格结构。
    包括 inter-grid 和 intra-grid 两部分。

    """

    distortion_loss = 10. * inter_grid_loss(overlap, mesh) + 10. * intra_grid_loss(mesh)

    return distortion_loss


def inter_grid_loss(overlap, mesh):

    ##############################
    # compute horizontal edges
    w_edges = mesh[:,:,0:grid_w,:] - mesh[:,:,1:grid_w+1,:]
    # compute angles of two successive horizontal edges
    cos_w = torch.sum(w_edges[:,:,0:grid_w-1,:] * w_edges[:,:,1:grid_w,:],3) / (torch.sqrt(torch.sum(w_edges[:,:,0:grid_w-1,:]*w_edges[:,:,0:grid_w-1,:],3))*torch.sqrt(torch.sum(w_edges[:,:,1:grid_w,:]*w_edges[:,:,1:grid_w,:],3)))
    # horizontal angle-preserving error for two successive horizontal edges
    delta_w_angle = 1 - cos_w
    # horizontal angle-preserving error for two successive horizontal grids
    delta_w_angle = delta_w_angle[:,0:grid_h,:] + delta_w_angle[:,1:grid_h+1,:]
    ##############################

    ##############################
    # compute vertical edges
    h_edges = mesh[:,0:grid_h,:,:] - mesh[:,1:grid_h+1,:,:]
    # compute angles of two successive vertical edges
    cos_h = torch.sum(h_edges[:,0:grid_h-1,:,:] * h_edges[:,1:grid_h,:,:],3) / (torch.sqrt(torch.sum(h_edges[:,0:grid_h-1,:,:]*h_edges[:,0:grid_h-1,:,:],3))*torch.sqrt(torch.sum(h_edges[:,1:grid_h,:,:]*h_edges[:,1:grid_h,:,:],3)))
    # vertical angle-preserving error for two successive vertical edges
    delta_h_angle = 1 - cos_h
    # vertical angle-preserving error for two successive vertical grids
    delta_h_angle = delta_h_angle[:,:,0:grid_w] + delta_h_angle[:,:,1:grid_w+1]
    ##############################

    # on overlapping regions
    depth_diff_w = (1-torch.abs(overlap[:,:,0:grid_w-1] - overlap[:,:,1:grid_w])) * overlap[:,:,0:grid_w-1]
    error_w = depth_diff_w * delta_w_angle
    # on overlapping regions
    depth_diff_h = (1-torch.abs(overlap[:,0:grid_h-1,:] - overlap[:,1:grid_h,:])) * overlap[:,0:grid_h-1,:]
    error_h = depth_diff_h * delta_h_angle

    return torch.mean(error_w) + torch.mean(error_h)



# intra-grid constraint
def intra_grid_loss(pts):

    max_w = 512/grid_w * 2
    max_h = 512/grid_h * 2

    delta_x = pts[:,:,1:grid_w+1,0] - pts[:,:,0:grid_w,0]
    delta_y = pts[:,1:grid_h+1,:,1] - pts[:,0:grid_h,:,1]

    loss_x = F.relu(delta_x - max_w)
    loss_y = F.relu(delta_y - max_h)
    loss = torch.mean(loss_x) + torch.mean(loss_y)


    return loss


#!! --------------------------------------------------- 新定义的 rectangle 项 ---------------------------------------------------

# for train.py
def cal_rectangle_loss(overlap, mesh):
    """
    新定义的 rectangle 项，用于矩形化约束。
    包括矩形形状约束、矩形尺寸约束、网格翻转惩罚三部分

    """

    w_edges = mesh[:,:,1:grid_w+1,:] - mesh[:,:,0:grid_w,:]  # 自左向右
    h_edges = mesh[:,1:grid_h+1,:,:] - mesh[:,0:grid_h,:,:]  # 自上向下

    # 矩形形状约束
    w_shape_loss = torch.abs(w_edges[:,:,:,1]) * grid_w / 512.
    h_shape_loss = torch.abs(h_edges[:,:,:,0]) * grid_h / 512.
    rectangle_shape_loss = torch.mean(w_shape_loss) + torch.mean(h_shape_loss)

    # 矩形尺寸约束
    w_size_loss = torch.abs((torch.abs(w_edges[:,:,:,0]) * grid_w / 512.) - 1. + 1e-6)
    h_size_loss = torch.abs((torch.abs(h_edges[:,:,:,1]) * grid_h / 512.) - 1. + 1e-6)
    rectangle_size_loss = torch.mean(w_size_loss) + torch.mean(h_size_loss)

    # 网格折叠翻转约束
    x_fold_loss = F.relu(-w_edges[:,:,:,0])
    y_fold_loss = F.relu(-h_edges[:,:,:,1])
    mesh_fold_loss = torch.mean(x_fold_loss) + torch.mean(y_fold_loss)

    rectangle_loss = 0.5 * rectangle_shape_loss + 0.2 * rectangle_size_loss + 10. * mesh_fold_loss

    return rectangle_loss