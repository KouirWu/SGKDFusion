import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.autograd import Variable

import numpy as np

from math import exp
from packaging import version



def gaussian(window_size, sigma):

    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])

    return gauss/gauss.sum()



def create_window(window_size, channel):

    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)

    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)

    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())

    return window



def _ssim(img1, img2, window, window_size, channel, size_average = True):

    mu1 = F.conv2d(img1, window, padding = window_size//2, groups = channel)

    mu2 = F.conv2d(img2, window, padding = window_size//2, groups = channel)



    mu1_sq = mu1.pow(2)

    mu2_sq = mu2.pow(2)

    mu1_mu2 = mu1*mu2



    sigma1_sq = F.conv2d(img1*img1, window, padding = window_size//2, groups = channel) - mu1_sq

    sigma2_sq = F.conv2d(img2*img2, window, padding = window_size//2, groups = channel) - mu2_sq

    sigma12 = F.conv2d(img1*img2, window, padding = window_size//2, groups = channel) - mu1_mu2



    C1 = 0.01**2

    C2 = 0.03**2



    ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))



    if size_average:

        return ssim_map.mean()

    else:

        return ssim_map.mean(1).mean(1).mean(1)



class SSIM(torch.nn.Module):

    def __init__(self, window_size = 11, size_average = True):

        super(SSIM, self).__init__()

        self.window_size = window_size

        self.size_average = size_average

        self.channel = 1

        self.window = create_window(window_size, self.channel)



    def forward(self, img1, img2):

        (_, channel, _, _) = img1.size()



        if channel == self.channel and self.window.data.type() == img1.data.type():

            window = self.window

        else:

            window = create_window(self.window_size, channel)

            

            if img1.is_cuda:

                window = window.cuda(img1.get_device())

            window = window.type_as(img1)

            

            self.window = window

            self.channel = channel





        return _ssim(img1, img2, window, self.window_size, channel, self.size_average)



def ssim(img1, img2, window_size = 11, size_average = True):

    (_, channel, _, _) = img1.size()

    window = create_window(window_size, channel)

    

    if img1.is_cuda:

        window = window.cuda(img1.get_device())

    window = window.type_as(img1)

    

    return _ssim(img1, img2, window, window_size, channel, size_average)


def CRLOSS( dehaze, gt):

        loss = []
        for dehaze_feature, gt_feature in zip(dehaze, gt):
            loss.append(F.mse_loss(dehaze_feature, gt_feature))

        return sum(loss) / len(loss)


class TripletLoss(nn.Module):
    def __init__(self, alpha=0.2):
        super(TripletLoss, self).__init__()
        self.alpha = alpha

    def forward(self, anchor, positive, negative):
        distance_positive = torch.norm(anchor - positive, dim=1)
        distance_negative = torch.norm(anchor - negative, dim=1)
        loss = torch.mean(torch.relu(distance_positive - distance_negative + self.alpha))
        return loss


class PatchNCELoss(nn.Module):
    def __init__(self, device='cuda:0'):
        super().__init__()
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss(reduction='none')
        self.mask_dtype = torch.uint8 if version.parse(torch.__version__) < version.parse('1.2.0') else torch.bool
        self.device = device

    def forward(self, feat_fv,feat_v,img_blur):
        batchSize = feat_fv.shape[0]

        dim = feat_fv.shape[1]
        T = 0.07

        feat_fv = F.normalize(feat_fv, dim=1)
        # feat_fi = F.normalize(feat_fi, dim=1)
        feat_v = F.normalize(feat_v, dim=1)
        feat_i = F.normalize(img_blur, dim=1)


        l_pos_v = torch.bmm(feat_fv.view(batchSize, 1, -1), feat_v.view(batchSize, -1, 1))
        l_pos_v = l_pos_v.view(batchSize, 1)

        # l_pos_i = torch.bmm(feat_fi.view(batchSize, 1, -1), feat_i.view(batchSize, -1, 1))
        # l_pos_i = l_pos_i.view(batchSize, 1)



        l_pos = torch.zeros((batchSize, 1)).to(self.device)
        l_neg = torch.zeros((batchSize, batchSize-1)).to(self.device)

        for b in range(batchSize):

            # if l_pos_v[b] >= l_pos_i[b]:
                # pos logit
                l_pos_batch = l_pos_v[b].unsqueeze(0)
                l_pos = l_pos.scatter_add_(0, torch.tensor([[b]]).to(self.device), l_pos_batch)

                # neg logit
                feat_v_without_pos = feat_v[torch.arange(feat_v.size(0)) != b]
                # feat_v_without_pos = feat_i[torch.arange(feat_i.size(0))]
                # feat_v_without_pos = feat_v_without_pos[:399, :]
                index_base = [b for _ in range(batchSize-1)]
                index = torch.tensor([index_base]).to(self.device)
                l_neg_batch = torch.bmm(feat_fv[b].unsqueeze(0).unsqueeze(0), feat_v_without_pos.view(1, -1, dim).transpose(2, 1))
                l_neg_batch = l_neg_batch.view(-1, batchSize-1)
                l_neg = l_neg.scatter_add_(0, index, l_neg_batch)
            # else:
            #     # pos logit
            #     l_pos_batch = l_pos_i[b].unsqueeze(0)
            #     l_pos = l_pos.scatter_add_(0, torch.tensor([[b]]).to(self.device), l_pos_batch)
            #
            #     # neg logit
            #     feat_i_without_pos = feat_i[torch.arange(feat_i.size(0)) != b]
            #     index_base = [b for _ in range(batchSize-1)]
            #     index = torch.tensor([index_base]).to(self.device)
            #     l_neg_batch = torch.bmm(feat_fi[b].unsqueeze(0).unsqueeze(0), feat_i_without_pos.view(1, -1, dim).transpose(2, 1))
            #     l_neg_batch = l_neg_batch.view(-1, batchSize-1)
            #     l_neg = l_neg.scatter_add_(0, index, l_neg_batch)

        out = torch.cat((l_pos, l_neg), dim=1) / T
        loss = self.cross_entropy_loss(out, torch.zeros(out.size(0), dtype=torch.long,
                                                        device=feat_fv.device))
        return loss

def image_edge(image):
    image = image
    b,c,h, w = image.shape
    k = torch.tensor([-1, 0, 0, 1], dtype=torch.float).cuda()
    k = k.view(1, 1, 2, 2)

    z = F.conv2d(image, k, padding=0)
    return z
