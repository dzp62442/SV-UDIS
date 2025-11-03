import torch
import torch.nn as nn
import torch.nn.functional as F


def build_composition_model(net, warp_tensors, mask_tensors):

    learned_masks = [[] for _ in range(len(warp_tensors))]
    
    # 计算相邻两张图像之间的融合掩码
    for i in range(len(warp_tensors) - 1):  # [0, len(warp_tensors) - 2]
        out  = net(warp_tensors[i], warp_tensors[i+1], mask_tensors[i], mask_tensors[i+1])
        learned_mask1 = (mask_tensors[i] - mask_tensors[i]*mask_tensors[i+1]) + mask_tensors[i]*mask_tensors[i+1]*out
        learned_mask2 = (mask_tensors[i+1] - mask_tensors[i]*mask_tensors[i+1]) + mask_tensors[i]*mask_tensors[i+1]*(1-out)
        learned_masks[i].append(learned_mask1)
        learned_masks[i+1].append(learned_mask2)

    # 同一张图像的多张掩码取最小值
    for i in range(len(warp_tensors)):
        if len(learned_masks[i]) == 1:
            learned_masks[i] = learned_masks[i][0]
        else:
            learned_masks[i] = torch.min(learned_masks[i][0], learned_masks[i][1])
    
    # 应用融合掩码生成融合图像
    stitched_image = torch.zeros_like(warp_tensors[0])
    for i in range(len(warp_tensors)):
        stitched_image += (warp_tensors[i] + 1.) * learned_masks[i]
    stitched_image -= 1.

    out_dict = {}
    out_dict.update(learned_masks = learned_masks, stitched_image = stitched_image)

    return out_dict


class DownBlock(nn.Module):

    def __init__(self, inchannels, outchannels, dilation, pool=True):
        super(DownBlock, self).__init__()
        blk = []
        if pool:
            blk.append(nn.MaxPool2d(kernel_size=2, stride=2))
        blk.append(nn.Conv2d(inchannels, outchannels, kernel_size=3, padding=1, dilation = dilation))
        blk.append(nn.ReLU(inplace=True))
        blk.append(nn.Conv2d(outchannels, outchannels, kernel_size=3, padding=1, dilation = dilation))
        blk.append(nn.ReLU(inplace=True))
        self.layer = nn.Sequential(*blk)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        return self.layer(x)

class UpBlock(nn.Module):

    def __init__(self, inchannels, outchannels, dilation):
        super(UpBlock, self).__init__()
        #self.convt = nn.ConvTranspose2d(inchannels, outchannels, kernel_size=2, stride=2)
        self.halfChanelConv = nn.Sequential(
            nn.Conv2d(inchannels, outchannels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
            )

        self.conv = nn.Sequential(
            nn.Conv2d(inchannels, outchannels, kernel_size=3, padding=1, dilation = dilation),
            nn.ReLU(inplace=True),
            nn.Conv2d(outchannels, outchannels, kernel_size=3, padding=1, dilation = dilation),
            nn.ReLU(inplace=True)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x1, x2):
        x1 = F.interpolate(x1, size = (x2.size()[2], x2.size()[3]), mode='nearest')
        x1 = self.halfChanelConv(x1)
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x

# predict the composition mask of img1
class MultiCompositionNetwork(nn.Module):
    
    def __init__(self, nclasses=1):
        super(MultiCompositionNetwork, self).__init__()

        self.down1 = DownBlock(3, 32, 1, pool=False)
        self.down2 = DownBlock(32, 64, 2)
        self.down3 = DownBlock(64, 128, 3)
        self.down4 = DownBlock(128, 256, 4)
        self.down5 = DownBlock(256, 512, 5)
        self.up1 = UpBlock(512, 256, 4)
        self.up2 = UpBlock(256, 128, 3)
        self.up3 = UpBlock(128, 64, 2)
        self.up4 = UpBlock(64, 32, 1)

        self.out = nn.Sequential(
            nn.Conv2d(32, nclasses, kernel_size=1),
            nn.Sigmoid()
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x, y, m1, m2):

        x1 = self.down1(x)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        x5 = self.down5(x4)

        y1 = self.down1(y)
        y2 = self.down2(y1)
        y3 = self.down3(y2)
        y4 = self.down4(y3)
        y5 = self.down5(y4)

        res = self.up1(x5-y5, x4-y4)
        res = self.up2(res, x3-y3)
        res = self.up3(res, x2-y2)
        res = self.up4(res, x1-y1)
        res = self.out(res)

        return res


