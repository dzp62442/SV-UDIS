import argparse
import torch
from torch.utils.data import DataLoader
import os
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from network import build_composition_model, MultiCompositionNetwork
from dataset import MultiCompositionDataset
import glob
from loss import cal_boundary_term, cal_smooth_term_stitch, cal_smooth_term_diff
from utils.utils import *
from loguru import logger
import shutil
import setproctitle
from datetime import datetime
import yaml


PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir))  # UDIS2/MultiWarp 文件夹
MODEL_DIR = os.path.join(PROJ_ROOT, 'model/')
SUMMARY_DIR = os.path.join(PROJ_ROOT, 'summary')
writer = SummaryWriter(log_dir=SUMMARY_DIR)
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)
if not os.path.exists(SUMMARY_DIR):
    os.makedirs(SUMMARY_DIR)



def train(args):
    with open(os.path.join(PROJ_ROOT, 'config/train_cfg.yaml'), 'r', encoding='utf-8') as file:
        train_cfg = yaml.safe_load(file)

    os.environ['CUDA_DEVICES_ORDER'] = "PCI_BUS_ID"
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    if (not torch.cuda.is_available()):
        logger.error('No GPU available!')
        return

    # dataset
    logger.info('<==================== Loading data ===================>')
    train_data = MultiCompositionDataset(config=train_cfg, is_train=True)
    train_loader = DataLoader(dataset=train_data, batch_size=train_cfg['batch_size'], num_workers=4, shuffle=True, drop_last=True)
    total_samples = len(train_loader.dataset)
    logger.info('total samples: {}'.format(total_samples))

    # define the network
    logger.info('<==================== Defining network ===================>')
    net = MultiCompositionNetwork()
    print(net)
    if torch.cuda.is_available():
        net = net.cuda()

    # define the optimizer and learning rate
    optimizer = optim.Adam(net.parameters(), lr=train_cfg['initial_lr'], betas=(0.9, 0.999), eps=1e-08)
    scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.97)

    # 加载预训练模型
    logger.info('<==================== Loading ckpt ===================>')
    model_path = os.path.join(MODEL_DIR, train_cfg['model'])
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path)
        state_dict = checkpoint['model']
        for param_tensor in state_dict:
            print(param_tensor, "\t", state_dict[param_tensor].size())        
        net.load_state_dict(state_dict, strict=False)
        if train_cfg['continue_optimizer']:
            optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']
        glob_iter = checkpoint['glob_iter']
        scheduler.last_epoch = start_epoch
        logger.info('load model from {} with start_epoch {}!'.format(model_path, start_epoch))
    else:
        start_epoch = 0
        glob_iter = 0
        logger.warning('training from stratch!')


    logger.info('<==================== start training ===================>')
    max_epoch = train_cfg['max_epoch'] + start_epoch
    logger.info("start epoch {}, max epoch {}".format(start_epoch, max_epoch))

    for epoch in range(start_epoch, max_epoch):

        net.train()
        sigma_total_loss = 0.
        sigma_boundary_loss = 0.
        sigma_smooth1_loss = 0.
        sigma_smooth2_loss = 0.

        logger.info('epoch {}, lr={:.12f}'.format(epoch, optimizer.state_dict()['param_groups'][0]['lr']))

        for i, batch_value in enumerate(train_loader):

            warp_tensors, mask_tensors = [], []
            for img_idx in range(train_cfg['input_img_num']):
                warp_tensor = batch_value[0][img_idx].float()
                mask_tensor = batch_value[1][img_idx].float()
                if torch.cuda.is_available():
                    warp_tensor = warp_tensor.cuda()
                    mask_tensor = mask_tensor.cuda()
                warp_tensors.append(warp_tensor)
                mask_tensors.append(mask_tensor)

            # forward, backward, update weights
            optimizer.zero_grad()
            batch_out = build_composition_model(net, warp_tensors, mask_tensors)

            stitched_image = batch_out['stitched_image']
            learned_masks = batch_out['learned_masks']

            # boundary term
            boundary_loss, boundary_mask1 = cal_boundary_term( warp_tensors[0],  warp_tensors[1], mask_tensors[0], mask_tensors[1], stitched_image)
            boundary_loss = 10000 * boundary_loss

            #  smooth term
            # on stitched image
            smooth1_loss = cal_smooth_term_stitch(stitched_image, learned_masks[0])
            smooth1_loss = 1000* smooth1_loss
            # on different image
            smooth2_loss = cal_smooth_term_diff( warp_tensors[0],  warp_tensors[1], learned_masks[0], mask_tensors[0]*mask_tensors[1])
            smooth2_loss = 1000 * smooth2_loss


            total_loss = boundary_loss + smooth1_loss + smooth2_loss
            total_loss.backward()
            # clip the gradient
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=3, norm_type=2)
            optimizer.step()


            sigma_boundary_loss += boundary_loss.item()
            sigma_smooth1_loss += smooth1_loss.item()
            sigma_smooth2_loss += smooth2_loss.item()
            sigma_total_loss += total_loss.item()

            # 打印 Loss 并在 Tensorboard 中记录
            if i % train_cfg['score_print_fre'] == 0 and i != 0:
                average_total_loss = sigma_total_loss / train_cfg['score_print_fre']
                average_boundary_loss = sigma_boundary_loss/ train_cfg['score_print_fre']
                average_smooth1_loss = sigma_smooth1_loss/ train_cfg['score_print_fre']
                average_smooth2_loss = sigma_smooth2_loss/ train_cfg['score_print_fre']

                sigma_total_loss = 0.
                sigma_boundary_loss = 0.
                sigma_smooth1_loss = 0.
                sigma_smooth2_loss = 0.

                print("Training: Epoch[{:0>3}/{:0>3}] Iteration[{:0>3}]/[{:0>3}] Total Loss: {:.4f}   boundary loss: {:.4f}  smooth loss: {:.4f}  diff loss: {:.4f}   lr={:.8f}".format(epoch + 1, max_epoch, i + 1, len(train_loader), average_total_loss, average_boundary_loss, average_smooth1_loss, average_smooth2_loss, optimizer.state_dict()['param_groups'][0]['lr']))

                # visualization
                writer.add_image("inpu1", (warp_tensors[0][0]+1.)/2., glob_iter)
                writer.add_image("inpu2", (warp_tensors[1][0]+1.)/2., glob_iter)
                writer.add_image("stitched_image", (stitched_image[0]+1.)/2., glob_iter)
                writer.add_image("learned_mask1", learned_masks[0][0], glob_iter)
                writer.add_image("boundary_mask1", boundary_mask1[0], glob_iter)
                writer.add_scalar('lr', optimizer.state_dict()['param_groups'][0]['lr'], glob_iter)
                writer.add_scalar('total loss', average_total_loss, glob_iter)
                writer.add_scalar('average_boundary_loss', average_boundary_loss, glob_iter)
                writer.add_scalar('average_smooth1_loss', average_smooth1_loss, glob_iter)
                writer.add_scalar('average_smooth2_loss', average_smooth2_loss, glob_iter)

            glob_iter += 1

        scheduler.step()

        # 保存模型文件，并备份代码和配置文件
        if (epoch == start_epoch):  # 创建模型保存文件夹
            dataset_name = train_cfg['data_path'].split('/')[-3]
            now = datetime.now()
            model_save_dir = os.path.join(MODEL_DIR, dataset_name+'_'+now.strftime("%Y%m%d_%H%M%S"))
            os.makedirs(model_save_dir, exist_ok=True)
            shutil.copytree(os.path.join(PROJ_ROOT, 'Codes'), os.path.join(model_save_dir, 'Codes'), ignore=ignore_pycache)  # 备份代码文件夹
            shutil.copy(os.path.join(PROJ_ROOT, 'config/train_cfg.yaml'), os.path.join(model_save_dir, 'train_cfg.yaml'))  # 备份配置文件
        if ((epoch+1) % train_cfg['model_save_fre'] == 0 or (epoch+1) == max_epoch):
            filename ='epoch' + str(epoch+1).zfill(3) + '.pth'
            model_save_path = os.path.join(model_save_dir, filename)
            state = {'model': net.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch+1, "glob_iter": glob_iter}
            torch.save(state, model_save_path)
            logger.info('save model to {}'.format(model_save_path))

    logger.info('<==================== end training ===================>')


if __name__=="__main__":


    print('<==================== setting arguments ===================>\n')

    setproctitle.setproctitle("dzp")

    parser = argparse.ArgumentParser()

    parser.add_argument('--gpu', type=str, default='0')

    args = parser.parse_args()
    print(args)

    train(args)


