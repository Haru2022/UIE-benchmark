import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import models
import numpy as np
import cv2
import os

def SpectralNorm(module, mode=True):
    if mode:
        return nn.utils.spectral_norm(module)
    return module

def calc_mean_std(feat, eps=1e-5):
    # eps is a small value added to the variance to avoid divide-by-zero.
    size = feat.data.size()
    assert (len(size) == 4)
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std

# 固定参数，不进行训练
def set_parameter_requires_grad(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

#Refinement flow
class Refine(nn.Module):
    def __init__(self, in_channel):
        super(Refine, self).__init__()
        self.conv = nn.Conv2d(in_channel, in_channel, 3, 1, 1)
    def forward(self, x1, x2):
        out = x1+torch.mul(x1, x2)
        out = self.conv(out)
        return out

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = max_out
        return self.sigmoid(out)

class SpatialAttention_b(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention_b, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = max_out
        x = self.conv1(x)
        return self.sigmoid(x)

class Degradation_aware_module(nn.Module):
    def __init__(self, inchannals):
        super(Degradation_aware_module, self).__init__()
        self.conv1_1 = nn.Conv2d(inchannals, inchannals, 1, padding=0, bias=False)
        self.conv1_2 = nn.Conv2d(inchannals * 2, inchannals, 1, padding=0, bias=False)
        self.conv3_3 = nn.Conv2d(inchannals, inchannals, 3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()


    def forward(self, IQA, D):
        D_3 = self.conv3_3(D)
        max_out, _ = torch.max(D_3, dim=1, keepdim=True)
        x = self.sigmoid(max_out)
        out1 = IQA.mul(x)
        D_1 = self.conv1_1(D)
        D_1 = torch.cat((D_1, IQA), 1)
        out2 = self.conv1_2(D_1)
        out = out1 + out2
        return out

'''通道注意力'''
class CA_block(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CA_block, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.demo = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, kernel_size=1, stride=1, padding=0),
            #            nn.BatchNorm2d(channel//reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid())

    def forward(self, x):
        w = self.demo(self.avg_pool(x))
        return x * w

class my_enhance_net(nn.Module):
    def __init__(self):
        super(my_enhance_net, self).__init__()
        self.relu = nn.PReLU()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=1, stride=1, padding=0)
        self.conv1_1 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv1_2 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv1_3 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv1_4 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=1, stride=2, padding=0)
        self.conv2_1 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv2_2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv2_3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv2_4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=1, stride=2, padding=0)
        self.conv3_1 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.conv3_2 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv3_3 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv3_4 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)

        self.conv4 = nn.Conv2d(128, 256, kernel_size=1, stride=2, padding=0)
        self.conv4_1 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.conv4_2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv4_3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv4_4 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)

        self.ca1 = CA_block(256)
        self.ca2 = CA_block(128)
        self.ca3 = CA_block(64)
        self.ca4 = CA_block(32)

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv5_1 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv5_2 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv5_3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.conv5_4 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)

        self.conv6 = nn.Conv2d(512, 128, kernel_size=1, stride=1, padding=0)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv6_1 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv6_2 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv6_3 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.conv6_4 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)

        self.conv7 = nn.Conv2d(256, 64, kernel_size=1, stride=1, padding=0)
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv7_1 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv7_2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv7_3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv7_4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)

        self.conv8 = nn.Conv2d(128, 32, kernel_size=1, stride=1, padding=0)
        self.conv8_1 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv8_2 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv8_3 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.conv8_4 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)

        self.deconv = nn.Conv2d(64, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, img):
        conv1 = self.relu(self.conv1(img))
        # print('conv', conv.size())  #[16, 16, 224, 224]

        # first encoder
        conv1_1 = self.relu(self.conv1_1(conv1))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv1_2 = self.conv1_2(conv1_1)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv1_3 = (conv1 + conv1_2)

        conv1_4 = self.relu(self.conv1_3(conv1_3))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv1_5 = self.conv1_4(conv1_4)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv1_6 = (conv1_3 + conv1_5)

        # second encoder
        conv2 = self.conv2(conv1_6)
        conv2_1 = self.relu(self.conv2_1(conv1_6))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv2_2 = self.conv2_2(conv2_1)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv2_3 = (conv2 + conv2_2)

        conv2_4 = self.relu(self.conv2_3(conv2_3))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv2_5 = self.relu(self.conv2_4(conv2_4))
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv2_6 = (conv2_3 + conv2_5)

        # third encoder
        conv3 = self.conv3(conv2_6)
        conv3_1 = self.relu(self.conv3_1(conv2_6))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv3_2 = self.relu(self.conv3_2(conv3_1))
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv3_3 = (conv3 + conv3_2)

        conv3_4 = self.relu(self.conv3_3(conv3_3))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv3_5 = self.conv3_4(conv3_4)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv3_6 = (conv3_3 + conv3_5)

        # forth encoder
        conv4 = self.conv4(conv3_6)
        conv4_1 = self.relu(self.conv4_1(conv3_6))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv4_2 = self.relu(self.conv4_2(conv4_1))
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv4_3 = (conv4 + conv4_2)

        conv4_4 = self.relu(self.conv4_3(conv4_3))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv4_5 = self.conv4_4(conv4_4)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv4_6 = (conv4_3 + conv4_5)

        # first decoder
        conv5_1 = self.relu(self.conv5_1(conv4_6))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv5_2 = self.relu(self.conv5_2(conv5_1))
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv5_3 = (conv4_6 + conv5_2)

        conv5_4 = self.relu(self.conv5_3(conv5_3))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv5_5 = self.conv5_4(conv5_4)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv5_6 = torch.cat((self.ca1(conv4_6), (conv5_3 + conv5_5)), 1)

        # second decoder
        conv6 = self.up1(self.conv6(conv5_6))
        conv6_1 = self.relu(self.conv6_1(conv6))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv6_2 = self.relu(self.conv6_2(conv6_1))
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv6_3 = (conv6 + conv6_2)

        conv6_4 = self.relu(self.conv6_3(conv6_3))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv6_5 = self.conv6_4(conv6_4)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv6_6 = torch.cat((self.ca2(conv3_6), (conv6_3 + conv6_5)), 1)

        # third decoder
        conv7 = self.up2(self.conv7(conv6_6))
        conv7_1 = self.relu(self.conv7_1(conv7))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv7_2 = self.relu(self.conv7_2(conv7_1))
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv7_3 = (conv7 + conv7_2)

        conv7_4 = self.relu(self.conv7_3(conv7_3))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv7_5 = self.conv7_4(conv7_4)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv7_6 = torch.cat((self.ca3(conv2_6), (conv7_3 + conv7_5)), 1)

        # forth decoder
        conv8 = self.up3(self.conv8(conv7_6))
        conv8_1 = self.relu(self.conv8_1(conv8))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv8_2 = self.relu(self.conv8_2(conv8_1))
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv8_3 = (conv8 + conv8_2)

        conv8_4 = self.relu(self.conv8_3(conv8_3))
        # print('conv3x3_1', conv3x3_1.size())  #[16, 16, 224, 224]
        conv8_5 = self.conv8_4(conv8_4)
        # print('conv3x1_1', conv3x1_1.size())  #[16, 16, 224, 224]
        conv8_6 = torch.cat((self.ca4(conv1_6), (conv8_3 + conv8_5)), 1)

        restore_output = self.relu(self.deconv(conv8_6))
        # print("restore_output", restore_output.size())  # [16, 3, 224, 224]

        output = restore_output + img
        output = torch.clamp(output, min=0.0, max=1.0)

        # return restore_output, output
        return conv5_6, conv6_6, conv7_6, conv8_6, restore_output, output

class NRnet_nonpatch(nn.Module):
    def __init__(self):
        """
        :param weighted_average: weighted average or not?
        """
        super(NRnet_nonpatch, self).__init__()
        # 加载预训练模型
        model_iqa_1 = models.resnet50(pretrained=True)
        # 质量评价层
        self.IQA_layers_1_1 = nn.Sequential(
            model_iqa_1.conv1,
            model_iqa_1.bn1,
            model_iqa_1.relu,
            model_iqa_1.maxpool,
            model_iqa_1.layer1
        )
        self.IQA_layers_1_2 = nn.Sequential(
            model_iqa_1.layer2
        )
        self.IQA_layers_1_3 = nn.Sequential(
            model_iqa_1.layer3
        )
        self.IQA_layers_1_4 = nn.Sequential(
            model_iqa_1.layer4
        )
        self.iqa1 = nn.Sequential(
            nn.Conv2d(256, 64, 3, 1, 1),
            nn.BatchNorm2d(64, 0.9),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 64, 1, 1, 0)
        )
        self.iqa2 = nn.Sequential(
            nn.Conv2d(512, 128, 3, 1, 1),
            nn.BatchNorm2d(128, 0.9),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 128, 1, 1, 0)
        )
        self.iqa3 = nn.Sequential(
            nn.Conv2d(1024, 256, 3, 1, 1),
            nn.BatchNorm2d(256, 0.9),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 256, 1, 1, 0)
        )
        self.iqa4 = nn.Sequential(
            nn.Conv2d(2048, 512, 3, 1, 1),
            nn.BatchNorm2d(512, 0.9),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(512, 512, 1, 1, 0)
        )
        # # attention
        self.DA_1 = Degradation_aware_module(64)
        self.DA_2 = Degradation_aware_module(128)
        self.DA_3 = Degradation_aware_module(256)
        self.DA_4 = Degradation_aware_module(512)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.prelu = nn.PReLU()
        self.VCR = my_enhance_net().cuda()
        checkpoint_model = './model/pretrain-model-epochs100.pth'
        checkpoint = torch.load(checkpoint_model, map_location='cpu')
        self.VCR.load_state_dict(checkpoint['model'])
        self.VCR.eval()

        self.fc1 = nn.Linear(960, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 1)

    def forward_single(self, x):
        """
        :param data: distorted and reference patches of images
        :return: quality of images/patches
        """
        # IQA
        x_iqa_1 = self.IQA_layers_1_1(x)#[4, 256, 56, 56]
        # x_iqa_1 = x_iqa_1 * y_3_1 * z_3_1
        x_iqa_2 = self.IQA_layers_1_2(x_iqa_1)#[4, 512, 28, 28]
        # x_iqa_2 = x_iqa_2 * y_6_1 * z_6_1
        x_iqa_3 = self.IQA_layers_1_3(x_iqa_2)#[4, 1024, 14, 14]
        # x_iqa_3 = x_iqa_3 * y_9_1 * z_9_1
        x_iqa_4 = self.IQA_layers_1_4(x_iqa_3)#[4, 2048, 7, 7]
        x_iqa_1 = self.iqa1(x_iqa_1)
        x_iqa_2 = self.iqa2(x_iqa_2)
        x_iqa_3 = self.iqa3(x_iqa_3)
        x_iqa_4 = self.iqa4(x_iqa_4)

        # 重建
        d1, d2, d3, d4, d5, d6 = self.VCR(x)
        # print('d1', d1.size())#[4, 512, 28, 28]
        # print('d2', d2.size())#[4, 256, 56, 56]
        # print('d3', d3.size())#[4, 128, 112, 112]
        # print('d4', d4.size())#[4, 64, 224, 224]

        # d4_c = x_iqa_1.mul(self.CA_1(d4))
        # d4_cs = d4_c.mul(self.SA_1(d4))
        d4_cs = self.DA_1(x_iqa_1, d4)
        c1 = self.gap(d4_cs)

        # d3_c = x_iqa_2.mul(self.CA_2(d3))
        # d3_cs = d3_c.mul(self.SA_2(d3))
        d3_cs = self.DA_2(x_iqa_2, d3)
        c2 = self.gap(d3_cs)

        # d2_c = x_iqa_3.mul(self.CA_3(d2))
        # d2_cs = d2_c.mul(self.SA_3(d2))
        d2_cs = self.DA_3(x_iqa_3, d2)
        c3 = self.gap(d2_cs)

        # d1_c = x_iqa_4.mul(self.CA_4(d1))
        # d1_cs = d1_c.mul(self.SA_4(d1))
        d1_cs = self.DA_4(x_iqa_4, d1)
        c4 = self.gap(d1_cs)

        full1 = torch.cat((c1, c2, c3, c4), 1)
        full1 = full1.squeeze(3).squeeze(2)
        q = self.prelu(self.fc1(full1))
        q = F.dropout(q)
        q = self.prelu(self.fc2(q))
        q = self.fc3(q)

        # h_iqa_1 = self.mul_add_1(x_iqa_1, l_3_1)
        # h_iqa_2 = self.IQA_layers_2_2(x_iqa_1)
        # h_iqa_2 = self.mul_add_2(h_iqa_2, l_6_1)
        # h_iqa_3 = self.IQA_layers_2_3(h_iqa_2)
        # h_iqa_3 = self.mul_add_3(h_iqa_3, l_9_1)
        # h_iqa_4 = self.IQA_layers_2_4(h_iqa_3)

        # H1 = x_iqa_4.size()[2]
        # W1 = x_iqa_4.size()[3]
        # H2 = h_iqa_4.size()[2]
        # W2 = h_iqa_4.size()[3]
        # x_iqa_4 = x_iqa_4.view(N, 2048, H1 * W1)
        # h_iqa_4 = h_iqa_4.view(N, 2048, H2 * W2)
        # X = torch.bmm(x_iqa_4, torch.transpose(h_iqa_4, 1, 2)) / (H1 * W1)  # Bilinear
        # X = X.view(N, 2048 * 2048)
        # X = torch.sqrt(X + 1e-8)
        # X = torch.nn.functional.normalize(X)
        # X = self.fc(iqa)
        return q, d5, d6

    def forward(self, img0, img1):
        score_one, d5_1, d6_1 = self.forward_single(img0)
        score_two, d5_2, d6_2 = self.forward_single(img1)
        return score_one, score_two, d5_1, d6_1, d5_2, d6_2

class NRnet_nonpatch_test(nn.Module):
    """
    (Wa)DIQaM-NR Model
    """
    def __init__(self, weighted_average=True):
        """
        :param weighted_average: weighted average or not?
        """
        super(NRnet_nonpatch_test, self).__init__()
        # 加载预训练模型
        model_iqa_1 = models.resnet50(pretrained=True)
        # 质量评价层
        self.IQA_layers_1_1 = nn.Sequential(
            model_iqa_1.conv1,
            model_iqa_1.bn1,
            model_iqa_1.relu,
            model_iqa_1.maxpool,
            model_iqa_1.layer1
        )
        self.IQA_layers_1_2 = nn.Sequential(
            model_iqa_1.layer2
        )
        self.IQA_layers_1_3 = nn.Sequential(
            model_iqa_1.layer3
        )
        self.IQA_layers_1_4 = nn.Sequential(
            model_iqa_1.layer4
        )
        self.iqa1 = nn.Sequential(
            nn.Conv2d(256, 64, 3, 1, 1),
            nn.BatchNorm2d(64, 0.9),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(64, 64, 1, 1, 0)
        )
        self.iqa2 = nn.Sequential(
            nn.Conv2d(512, 128, 3, 1, 1),
            nn.BatchNorm2d(128, 0.9),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 128, 1, 1, 0)
        )
        self.iqa3 = nn.Sequential(
            nn.Conv2d(1024, 256, 3, 1, 1),
            nn.BatchNorm2d(256, 0.9),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 256, 1, 1, 0)
        )
        self.iqa4 = nn.Sequential(
            nn.Conv2d(2048, 512, 3, 1, 1),
            nn.BatchNorm2d(512, 0.9),
            nn.ReLU(),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True),
            nn.Conv2d(512, 512, 1, 1, 0)
        )
        # # attention
        self.DA_1 = Degradation_aware_module(64)
        self.DA_2 = Degradation_aware_module(128)
        self.DA_3 = Degradation_aware_module(256)
        self.DA_4 = Degradation_aware_module(512)

        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.prelu = nn.PReLU()
        # self.VCR = VCRNet().cuda()
        self.VCR = my_enhance_net().cuda()
        checkpoint_model = './model/pretrain-model-epochs100.pth'
        checkpoint = torch.load(checkpoint_model, map_location='cpu')
        self.VCR.load_state_dict(checkpoint['model'])
        self.VCR.eval()

        self.fc1 = nn.Linear(960, 512)
        self.fc2 = nn.Linear(512, 512)
        self.fc3 = nn.Linear(512, 1)

    def forward_single(self, x):
        """
        :param data: distorted and reference patches of images
        :return: quality of images/patches
        """
        # IQA
        x_iqa_1 = self.IQA_layers_1_1(x)  # [4, 256, 56, 56]
        # x_iqa_1 = x_iqa_1 * y_3_1 * z_3_1
        x_iqa_2 = self.IQA_layers_1_2(x_iqa_1)  # [4, 512, 28, 28]
        # x_iqa_2 = x_iqa_2 * y_6_1 * z_6_1
        x_iqa_3 = self.IQA_layers_1_3(x_iqa_2)  # [4, 1024, 14, 14]
        # x_iqa_3 = x_iqa_3 * y_9_1 * z_9_1
        x_iqa_4 = self.IQA_layers_1_4(x_iqa_3)  # [4, 2048, 7, 7]
        x_iqa_1 = self.iqa1(x_iqa_1)
        x_iqa_2 = self.iqa2(x_iqa_2)
        x_iqa_3 = self.iqa3(x_iqa_3)
        x_iqa_4 = self.iqa4(x_iqa_4)

        # 重建
        d1, d2, d3, d4, d5, d6 = self.VCR(x)
        # print('d1', d1.size())#[4, 512, 28, 28]
        # print('d2', d2.size())#[4, 256, 56, 56]
        # print('d3', d3.size())#[4, 128, 112, 112]
        # print('d4', d4.size())#[4, 64, 224, 224]

        # d4_c = x_iqa_1.mul(self.CA_1(d4))
        # d4_cs = d4_c.mul(self.SA_1(d4))
        d4_cs = self.DA_1(x_iqa_1, d4)
        c1 = self.gap(d4_cs)

        # d3_c = x_iqa_2.mul(self.CA_2(d3))
        # d3_cs = d3_c.mul(self.SA_2(d3))
        d3_cs = self.DA_2(x_iqa_2, d3)
        c2 = self.gap(d3_cs)

        # d2_c = x_iqa_3.mul(self.CA_3(d2))
        # d2_cs = d2_c.mul(self.SA_3(d2))
        d2_cs = self.DA_3(x_iqa_3, d2)
        c3 = self.gap(d2_cs)

        # d1_c = x_iqa_4.mul(self.CA_4(d1))
        # d1_cs = d1_c.mul(self.SA_4(d1))
        d1_cs = self.DA_4(x_iqa_4, d1)
        c4 = self.gap(d1_cs)

        full1 = torch.cat((c1, c2, c3, c4), 1)
        full1 = full1.squeeze(3).squeeze(2)
        q = self.prelu(self.fc1(full1))
        q = F.dropout(q)
        q = self.prelu(self.fc2(q))
        q = self.fc3(q)

        # h_iqa_1 = self.mul_add_1(x_iqa_1, l_3_1)
        # h_iqa_2 = self.IQA_layers_2_2(x_iqa_1)
        # h_iqa_2 = self.mul_add_2(h_iqa_2, l_6_1)
        # h_iqa_3 = self.IQA_layers_2_3(h_iqa_2)
        # h_iqa_3 = self.mul_add_3(h_iqa_3, l_9_1)
        # h_iqa_4 = self.IQA_layers_2_4(h_iqa_3)

        # H1 = x_iqa_4.size()[2]
        # W1 = x_iqa_4.size()[3]
        # H2 = h_iqa_4.size()[2]
        # W2 = h_iqa_4.size()[3]
        # x_iqa_4 = x_iqa_4.view(N, 2048, H1 * W1)
        # h_iqa_4 = h_iqa_4.view(N, 2048, H2 * W2)
        # X = torch.bmm(x_iqa_4, torch.transpose(h_iqa_4, 1, 2)) / (H1 * W1)  # Bilinear
        # X = X.view(N, 2048 * 2048)
        # X = torch.sqrt(X + 1e-8)
        # X = torch.nn.functional.normalize(X)
        # X = self.fc(iqa)
        return q, d5, d6

    def forward(self, img0):
        score_one, d5, d6 = self.forward_single(img0)
        return score_one, d5, d6
