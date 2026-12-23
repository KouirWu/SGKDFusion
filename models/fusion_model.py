import torch
import torch.nn as nn
from models.DWT_IDWT_layer import *
from models.SCNet import SCConv
class Fusion_HDC_DWT_Net(nn.Module):
    def __init__(self):
        super(Fusion_HDC_DWT_Net, self).__init__()
        self.padding1 = nn.ReflectionPad2d((1,1,1,1))
        self.padding2 = nn.ReflectionPad2d((2, 2, 2, 2))
        self.padding3 = nn.ReflectionPad2d((3, 3, 3, 3))
        self.conv1_1 = nn.Sequential(nn.Conv2d(1, 16, 3,1,0,1,1),
                                     nn.ReLU())
        self.conv1_2 = nn.Sequential(nn.Conv2d(16, 16, 3,1,0,2,8),
                                     nn.ReLU())
        self.conv1_3 = nn.Sequential(nn.Conv2d(32, 32, 3,1,0,3,8),
                                     nn.ReLU())
        self.conv2_1 = nn.Sequential(nn.Conv2d(1, 16, 3,1,0,1,1),
                                     nn.ReLU())
        self.conv2_2 = nn.Sequential(nn.Conv2d(16, 16, 3,1,0,2,8),
                                     nn.ReLU())
        self.conv2_3 = nn.Sequential(nn.Conv2d(32, 32, 3,1,0,3,8),
                                     nn.ReLU())
        self.dwt_1=DWT_2D('haar')
        self.dwt_2 = DWT_2D('haar')
        self.idwt = IDWT_2D('haar')
        self.SConv_ir = SCConv(inplanes=64, planes=64, stride=1, padding=0, dilation=1, groups=16, pooling_r=2)
        self.SConv_vis = SCConv(inplanes=64, planes=64, stride=1, padding=0, dilation=1, groups=16, pooling_r=2)

        self.concat_ll =nn.Conv2d(128, 64, 1,1,0)
        self.concat_lh = nn.Conv2d(128, 64, 1, 1, 0)
        self.concat_hl = nn.Conv2d(128, 64, 1,1,0)
        self.concat_hh = nn.Conv2d(128, 64, 1,1,0)
        self.conv3_1 = nn.Sequential(nn.Conv2d(64, 64, 3,1,0),
                                     nn.ReLU())
        self.conv3_2 = nn.Sequential(nn.Conv2d(64, 32, 3,1,0),
                                     nn.ReLU())
        self.conv3_3 = nn.Sequential(nn.Conv2d(32, 1, 3,1,0),
                                     nn.ReLU())
    def forward(self, infrared, visible):
        conv1_1 = self.conv1_1(self.padding1(infrared))
        conv2_1 = self.conv2_1(self.padding1(visible))
        conv1_2 = self.conv1_2(self.padding2(conv1_1))
        conv2_2 = self.conv2_2(self.padding2(conv2_1))
        conv1_2 = torch.cat((conv1_1, conv1_2),dim=1)
        conv2_2 = torch.cat((conv2_2, conv2_1),dim=1)
        conv1_3 = self.conv1_3(self.padding3(conv1_2))
        conv2_3 = self.conv2_3(self.padding3(conv2_2))
        conv1_3 = torch.cat((conv1_2, conv1_3),dim=1)
        conv2_3 = torch.cat((conv2_2, conv2_3),dim=1)
        self.featuremap1 = torch.mean(conv2_1, dim=1)
        dwt_ll_1,dwt_lh_1,dwt_hl_1,dwt_hh_1=self.dwt_1(conv1_3)
        dwt_ll_2,dwt_lh_2,dwt_hl_2,dwt_hh_2 = self.dwt_2(conv2_3)
        dwt_ll_1 = self.SConv_ir(dwt_ll_1)
        dwt_ll_2 = self.SConv_vis(dwt_ll_2)
        concate_ll = torch.cat((dwt_ll_1, dwt_ll_2), dim=1)
        concate_conv_ll = self.concat_ll(concate_ll)
        coe_matrix_vis_ll = torch.sigmoid(concate_conv_ll)
        concate_ll = coe_matrix_vis_ll*dwt_ll_2+(1-coe_matrix_vis_ll)*dwt_ll_1

        concate_lh = torch.cat((dwt_lh_1, dwt_lh_2), dim=1)
        concate_conv_lh = self.concat_lh(concate_lh)
        coe_matrix_vis_lh = torch.sigmoid(concate_conv_lh)
        concate_lh = coe_matrix_vis_lh * dwt_lh_2 + (1 - coe_matrix_vis_lh) * dwt_lh_1

        concate_hl = torch.cat((dwt_hl_1, dwt_hl_2), dim=1)
        concate_conv_hl = self.concat_hl(concate_hl)
        coe_matrix_vis_hl = torch.sigmoid(concate_conv_hl)
        concate_hl = coe_matrix_vis_hl * dwt_hl_2 + (1 - coe_matrix_vis_hl) * dwt_hl_1

        concate_hh = torch.cat((dwt_hh_1, dwt_hh_2), dim=1)
        concate_conv_hh = self.concat_hh(concate_hh)
        coe_matrix_vis_hh = torch.sigmoid(concate_conv_hh)
        concate_hh = coe_matrix_vis_hh * dwt_hh_2 + (1 - coe_matrix_vis_hh) * dwt_hh_1

        concate = self.idwt(concate_ll,concate_lh,concate_hl,concate_hh)

        conv3_1 = nn.functional.relu(self.conv3_1(self.padding1(concate)))
        conv3_2 = nn.functional.relu(self.conv3_2(self.padding1(conv3_1)))
        conv3_3 = self.conv3_3(self.padding1(conv3_2))
        #conv3_4 = self.conv3_4(conv3_3)
        return conv3_3, concate
