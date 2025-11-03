import argparse
import torch
from torch.utils.data import DataLoader
import os
import torch.optim as optim
import torch.nn as nn
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from torch.utils.tensorboard import SummaryWriter
from network import build_model, MultiWarpNetwork
from dataset import MultiWarpDataset
from loss import cal_alignment_loss, cal_distortion_loss, cal_rectangle_loss
from utils.utils import *
from utils.timer import Timer
import glob
from loguru import logger
import setproctitle
import shutil
from datetime import datetime
import yaml
import time


PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))  # UDIS2/MultiWarp 文件夹
MODEL_DIR = os.path.join(PROJ_ROOT, 'model/')
SUMMARY_DIR = os.path.join(PROJ_ROOT, 'summary')
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
if not os.path.exists(SUMMARY_DIR):
    os.makedirs(SUMMARY_DIR)


def ddp_setup(rank, world_size):
    """
    Args:
        rank: Unique identifier of each process
        world_size: Total number of processes
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"
    torch.cuda.set_device(rank)
    init_process_group(backend="nccl", rank=rank, world_size=world_size)


class MultiWarpTrainer():
    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        torch.cuda.set_device(rank)
        torch.cuda.empty_cache()
        with open(os.path.join(PROJ_ROOT, 'config/train_cfg.yaml'), 'r', encoding='utf-8') as file:
            self.cfg = yaml.safe_load(file)
        with open(os.path.join(PROJ_ROOT, 'config/intrinsics.yaml'), 'r', encoding='utf-8') as file:
            self.intrinsics = yaml.safe_load(file)

        self.load_data()
        self.load_model()
        self.init_tensorboard()


    # 加载数据
    def load_data(self):
        logger.info('<==================== Loading data ===================>')
        self.train_data = MultiWarpDataset(config=self.cfg, intrinsics=self.intrinsics, is_train=True)
        self.train_loader = DataLoader(dataset=self.train_data, batch_size=self.cfg['batch_size'], sampler=DistributedSampler(self.train_data), num_workers=1, shuffle=False, drop_last=True)
        total_samples = len(self.train_loader.dataset)
        logger.info('total samples: {}'.format(total_samples))


    # 加载网络模型和预训练权重
    def load_model(self):
        # 加载网络模型
        logger.info('<==================== Defining network ===================>')
        self.net = MultiWarpNetwork(input_img_num=self.cfg['input_img_num'])
        self.net = nn.SyncBatchNorm.convert_sync_batchnorm(self.net)
        if self.rank == 0:
            print(self.net)
        self.net = self.net.cuda()

        # 定义优化器和学习率
        self.optimizer = optim.Adam(self.net.parameters(), lr=self.cfg['initial_lr'], betas=(0.9, 0.999), eps=1e-08)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.97)

        # 加载预训练权重
        logger.info('<==================== Loading ckpt ===================>')
        model_path = os.path.join(MODEL_DIR, self.cfg['model'])
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=f'cuda:{self.rank}')
            state_dict = checkpoint['model']
            if self.rank == 0:
                for param_tensor in state_dict:
                    print(param_tensor, "\t", state_dict[param_tensor].size())
            
            self.net.load_state_dict(state_dict)

            if self.cfg['continue_optimizer']:
                self.optimizer.load_state_dict(checkpoint['optimizer'])
            self.start_epoch = checkpoint['epoch']
            self.glob_iter = checkpoint['glob_iter']
            self.scheduler.last_epoch = self.start_epoch
            logger.info('load model from {} with start_epoch {}!'.format(model_path, self.start_epoch))
        else:
            self.start_epoch = 0
            self.glob_iter = 0
            logger.warning('training from stratch!')
        
        # DDP 封装模型
        self.net = DDP(self.net, device_ids=[self.rank])  # 先加载权重，再将模型转换为分布式模型


    # 初始化 TensorBoard 记录
    def init_tensorboard(self):
        dataset_name = self.cfg['data_path'].split('/')[-2]
        now = datetime.now()
        self.train_exp_name = dataset_name+'_'+now.strftime("%Y%m%d_%H%M%S")  # 训练实验名称
        tensorboard_save_dir = os.path.join(SUMMARY_DIR, self.train_exp_name)
        if self.rank == 0:
            os.makedirs(tensorboard_save_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=tensorboard_save_dir)


    # 保存模型文件，并备份代码和配置文件
    def save_model(self, epoch: int):
        if self.rank == 0:
            if (epoch == self.start_epoch):  # 创建模型保存文件夹
                self.model_save_dir = os.path.join(MODEL_DIR, self.train_exp_name)
                os.makedirs(self.model_save_dir, exist_ok=True)
                shutil.copytree(os.path.join(PROJ_ROOT, 'Codes'), os.path.join(self.model_save_dir, 'Codes'), ignore=ignore_pycache)  # 备份代码文件夹
                shutil.copy(os.path.join(PROJ_ROOT, 'config/train_cfg.yaml'), os.path.join(self.model_save_dir, 'train_cfg.yaml'))  # 备份配置文件
            if (epoch % self.cfg['model_save_fre'] == 0 or epoch == self.max_epoch):
                filename ='epoch' + str(epoch).zfill(3) + '.pth'
                model_save_path = os.path.join(self.model_save_dir, filename)
                state = {'model': self.net.module.state_dict(), 'optimizer': self.optimizer.state_dict(), 'epoch': epoch, "glob_iter": self.glob_iter}
                torch.save(state, model_save_path)
                logger.info('save model to {}'.format(model_save_path))


    # 记录并打印整个 epoch 的 Loss
    def summary_loss_epoch(self, epoch: int, loss_sigma_epoch: float, alignment_loss_sigma_epoch: float, distortion_loss_sigma_epoch: float, rectangle_loss_sigma_epoch: float):
        if self.rank == 0:
            average_loss_epoch = loss_sigma_epoch / len(self.train_loader)
            average_alignment_loss_epoch = alignment_loss_sigma_epoch / len(self.train_loader)
            average_distortion_loss_epoch = distortion_loss_sigma_epoch / len(self.train_loader)
            average_rectangle_loss_epoch = rectangle_loss_sigma_epoch / len(self.train_loader)
            self.writer.add_scalar('average_loss_epoch', average_loss_epoch, epoch)
            self.writer.add_scalar('average_alignment_loss_epoch', average_alignment_loss_epoch, epoch)
            self.writer.add_scalar('average_distortion_loss_epoch', average_distortion_loss_epoch, epoch)
            self.writer.add_scalar('average_rectangle_loss_epoch', average_rectangle_loss_epoch, epoch)
            logger.info("Epoch[{:0>3}/{:0>3}] Total Loss: {:.4f}  Alignment Loss: {:.4f}  Distortion Loss: {:.4f}  Rectangle Loss: {:.4f}  lr={:.8f}".format(
                epoch, self.max_epoch, average_loss_epoch, average_alignment_loss_epoch, average_distortion_loss_epoch, average_rectangle_loss_epoch, self.optimizer.state_dict()['param_groups'][0]['lr']))
            logger.info("-----------------------------------------")


    # 记录并打印若干个 batches 的 Loss
    def summary_loss_some_batches(self, i: int, epoch: int, loss_sigma: float, alignment_loss_sigma: float, distortion_loss_sigma: float, rectangle_loss_sigma: float):
        if i % self.cfg['score_print_fre'] == 0 and i != 0:
            average_loss = loss_sigma / self.cfg['score_print_fre']
            average_alignment_loss = alignment_loss_sigma / self.cfg['score_print_fre']
            average_distortion_loss = distortion_loss_sigma / self.cfg['score_print_fre']
            average_rectangle_loss = rectangle_loss_sigma / self.cfg['score_print_fre']
            if self.rank == 0:                
                self.writer.add_scalar('lr', self.optimizer.state_dict()['param_groups'][0]['lr'], self.glob_iter)
                self.writer.add_scalar('average total loss', average_loss, self.glob_iter)
                self.writer.add_scalar('average alignment losss', average_alignment_loss, self.glob_iter)
                self.writer.add_scalar('average distortion loss', average_distortion_loss, self.glob_iter)
                self.writer.add_scalar('average rectangle loss', average_rectangle_loss, self.glob_iter)
                print("Epoch[{:0>3}/{:0>3}] Iteration[{:0>3}]/[{:0>3}] Average loss of {:d} batch:  Total Loss: {:.4f}  Alignment Loss: {:.4f}  Distortion Loss: {:.4f}  Rectangle Loss: {:.4f}  lr={:.8f}".format(
                    epoch, self.max_epoch, i + 1, len(self.train_loader), self.cfg['score_print_fre'], average_loss, average_alignment_loss, average_distortion_loss, average_rectangle_loss, self.optimizer.state_dict()['param_groups'][0]['lr']))
            return True  # 需要清零 loss_sigma 等变量
        else:
            return False  # 不需要清零 loss_sigma 等变量


    # 运行一个 epoch 的训练流程
    def run_epoch(self, epoch: int):
        self.train_loader.sampler.set_epoch(epoch)  # 根据不同的 epoch 值来对数据进行不同的打乱，分布式训练环境中确保数据的随机性同时在所有进程中保持一致
        self.net.train()
        loss_sigma, alignment_loss_sigma, distortion_loss_sigma, rectangle_loss_sigma = 0.0, 0.0, 0.0, 0.0  # score_print_fre 个 batch 的 loos 之和
        loss_sigma_epoch, alignment_loss_sigma_epoch, distortion_loss_sigma_epoch, rectangle_loss_sigma_epoch = 0.0, 0.0, 0.0, 0.0  # 整个 epoch 的 loos 之和

        logger.info('epoch {}, lr={:.12f}'.format(epoch, self.optimizer.state_dict()['param_groups'][0]['lr']))

        for i, batch_value in enumerate(self.train_loader):
            input_tensors, input_mask_tensors = [], []
            for img_idx in range(self.cfg['input_img_num']):
                input_tensor = batch_value[0][img_idx].float()
                input_mask_tensor = batch_value[1][img_idx].float()
                if torch.cuda.is_available():
                    input_tensor = input_tensor.cuda()
                    input_mask_tensor = input_mask_tensor.cuda()
                input_tensors.append(input_tensor)
                input_mask_tensors.append(input_mask_tensor)

            # forward, backward, update weights
            self.optimizer.zero_grad()
            out_dicts, ref_ids, tar_ids = build_model(self.net, input_tensors, input_mask_tensors, True, self.cfg['use_train_data_aug'])

            total_loss_batch, alignment_loss_batch, distortion_loss_batch, rectangle_loss_batch = 0.0, 0.0, 0.0, 0.0  # 一个 batch 的 loss
            for j, (ref, tar) in enumerate(zip(ref_ids, tar_ids)):
                # result
                H_output = out_dicts[j]['H_output']  # (bs, 6, 512, 512)
                H_output_inv = out_dicts[j]['H_output_inv']  # (bs, 6, 512, 512)
                tps_warp = out_dicts[j]['tps_warp']  # (bs, 3, 512, 512)
                tps_warp_mask = out_dicts[j]['tps_warp_mask']  # (bs, 3, 512, 512)
                mesh1 = out_dicts[j]['mesh1']  # (bs, (grid_h+1), (grid_w+1), 2)
                mesh2 = out_dicts[j]['mesh2']  # (bs, (grid_h+1), (grid_w+1), 2)
                overlap = out_dicts[j]['overlap']  # (bs, grid_h, grid_w)

                # 计算损失函数
                alignment_loss_batch += cal_alignment_loss(input_tensors[ref], input_tensors[tar], H_output, H_output_inv, tps_warp, tps_warp_mask)
                distortion_loss_batch += cal_distortion_loss(overlap, mesh2)
                rectangle_loss_batch += cal_rectangle_loss(overlap, mesh2)  # 新定义的矩形化约束项

                overlap_grid_num = torch.isclose(overlap, torch.tensor(0.0), atol=1e-4).sum().item() / self.cfg['batch_size']  # 计算重叠区域的网格数
                if (overlap_grid_num < 10):
                    logger.warning('overlap grid num is less than 10: {}'.format(overlap_grid_num))

                # Tensorboard 可视化
                if self.rank == 0 and i % self.cfg['score_print_fre'] == 0 and i != 0 and j == 0 and self.cfg['summary_imgs']:
                    self.writer.add_image("ref", (input_tensors[ref][0]+1.)/2., self.glob_iter)
                    self.writer.add_image("tar", (input_tensors[tar][0]+1.)/2., self.glob_iter)
                    self.writer.add_image("H_warp", (H_output[0,0:3,:,:]+1.)/2., self.glob_iter)
                    self.writer.add_image("H_warp_inv", (H_output_inv[0,0:3,:,:]+1.)/2., self.glob_iter)
                    self.writer.add_image("tps_warp", (tps_warp[0]+1.)/2., self.glob_iter)

            total_loss_batch += alignment_loss_batch + distortion_loss_batch + rectangle_loss_batch
            total_loss_batch.backward()

            # clip the gradient
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=3, norm_type=2)
            self.optimizer.step()

            # 记录 score_print_fre 个 batch 的 loos 之和
            alignment_loss_sigma += alignment_loss_batch.item()
            distortion_loss_sigma += distortion_loss_batch.item()
            rectangle_loss_sigma += rectangle_loss_batch.item()
            loss_sigma += total_loss_batch.item()
            # 记录整个 epoch 的 loos 之和
            alignment_loss_sigma_epoch += alignment_loss_batch.item()
            distortion_loss_sigma_epoch += distortion_loss_batch.item()
            rectangle_loss_sigma_epoch += rectangle_loss_batch.item()
            loss_sigma_epoch += total_loss_batch.item()

            # 记录并打印若干个 batches 的 Loss
            clear_flag = self.summary_loss_some_batches(i, epoch, loss_sigma, alignment_loss_sigma, distortion_loss_sigma, rectangle_loss_sigma)
            if clear_flag:    
                loss_sigma, alignment_loss_sigma, distortion_loss_sigma, rectangle_loss_sigma = 0.0, 0.0, 0.0, 0.0  # 清零

            self.glob_iter += 1

        self.scheduler.step()

        # 记录并打印整个 epoch 的 Loss
        self.summary_loss_epoch(epoch, loss_sigma_epoch, alignment_loss_sigma_epoch, distortion_loss_sigma_epoch, rectangle_loss_sigma_epoch)

        # 保存模型文件，并备份代码和配置文件
        self.save_model(epoch)


    # 训练
    def train(self):
        logger.info('<==================== start training ===================>')
        self.max_epoch = self.cfg['max_epoch'] + self.start_epoch
        logger.info("start epoch {}, max epoch {}".format(self.start_epoch, self.max_epoch))

        for epoch in range(self.start_epoch, self.max_epoch+1):  # [start_epoch, max_epoch]
            self.run_epoch(epoch)
        
        logger.info('<==================== end training ===================>')


def main(rank: int, world_size: int, save_every: int):
    ddp_setup(rank, world_size)
    print(rank, world_size, torch.cuda.current_device())
    setproctitle.setproctitle("dzp"+str(rank))
    
    trainer = MultiWarpTrainer(rank, world_size)
    trainer.train()

    destroy_process_group()
    print(f'End of rank {rank} !\n--------------------------------------------')


if __name__=="__main__":

    logger.info('<==================== setting arguments ===================>')
    setproctitle.setproctitle("dzp")
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    args = parser.parse_args()
    print(args)

    os.environ['CUDA_DEVICES_ORDER'] = "PCI_BUS_ID"
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    world_size = torch.cuda.device_count()
    print(world_size)

    mp.spawn(main, args=(world_size, 10), nprocs=world_size, join=True)
