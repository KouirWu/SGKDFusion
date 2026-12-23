import os
import torch
from torchvision import transforms, utils
import numpy as np
import glob
import random
import PIL
from PIL import Image
#from flowlib import read, read_weights_file
from skimage import io, transform
import re
from skimage.util import random_noise
from pywt import dwt2, idwt2
device = 'cuda'
from torchvision.utils import save_image
from torch.utils.data.dataset import Dataset
from torch.utils.data import DataLoader
import cv2


def prepare_data_path(dataset_path):
    filenames = os.listdir(dataset_path)
    data_dir = dataset_path
    data = glob.glob(os.path.join(data_dir, "*.bmp"))
    data.extend(glob.glob(os.path.join(data_dir, "*.tif")))
    data.extend(glob.glob((os.path.join(data_dir, "*.jpg"))))
    data.extend(glob.glob((os.path.join(data_dir, "*.png"))))
    data.sort()
    filenames.sort()
    return data, filenames


class Fusion_dataset(Dataset):
    def __init__(self, split, ir_path=None, vi_path=None):
        super(Fusion_dataset, self).__init__()
        assert split in ['train', 'val', 'test'], 'split must be "train"|"val"|"test"'

        if split == 'train':
            data_dir_vis = 'F:/MSRS/Visible/train/MSRS/'
            data_dir_ir = 'F:/MSRS/Infrared/train/MSRS/'
            data_dir_label = 'F:/MSRS/Label/train/MSRS/'
            self.filepath_vis, self.filenames_vis = prepare_data_path(data_dir_vis)
            self.filepath_ir, self.filenames_ir = prepare_data_path(data_dir_ir)
            self.filepath_label, self.filenames_label = prepare_data_path(data_dir_label)
            self.split = split
            self.length = min(len(self.filenames_vis), len(self.filenames_ir))

        elif split == 'val':
            data_dir_vis = vi_path
            data_dir_ir = ir_path
            self.filepath_vis, self.filenames_vis = prepare_data_path(data_dir_vis)
            self.filepath_ir, self.filenames_ir = prepare_data_path(data_dir_ir)
            self.split = split
            self.length = min(len(self.filenames_vis), len(self.filenames_ir))

    def __getitem__(self, index):
        if self.split=='train':
            vis_path = self.filepath_vis[index]
            ir_path = self.filepath_ir[index]
            label_path = self.filepath_label[index]
            image_vis = np.array(Image.open(vis_path))
            image_inf = cv2.imread(ir_path, 0)
            label = np.array(Image.open(label_path))
            image_vis = (
                np.asarray(Image.fromarray(image_vis), dtype=np.float32).transpose(
                    (2, 0, 1)
                )
                / 255.0
            )
            image_ir = np.asarray(Image.fromarray(image_inf), dtype=np.float32) / 255.0
            image_ir = np.expand_dims(image_ir, axis=0)
            label = np.asarray(Image.fromarray(label), dtype=np.int64)
            name = self.filenames_vis[index]
            return (
                torch.tensor(image_vis),
                torch.tensor(image_ir),
                torch.tensor(label),
                name,
            )
        elif self.split=='val':
            vis_path = self.filepath_vis[index]
            ir_path = self.filepath_ir[index]
            image_vis = np.array(Image.open(vis_path).convert('RGB'))
            # image_inf = cv2.imread(ir_path, 1)
            image_vis = (
                np.asarray(Image.fromarray(image_vis), dtype=np.float32).transpose(
                    (2, 0, 1)
                )
                / 255.0
            )
            image_ir = np.array(Image.open(ir_path).convert('RGB'))
            # image_inf = cv2.imread(ir_path, 1)
            image_ir = (
                    np.asarray(Image.fromarray(image_ir), dtype=np.float32).transpose(
                        (2, 0, 1)
                    )
                    / 255.0
            )
            name = self.filenames_vis[index]
            return (
                torch.tensor(image_vis),
                torch.tensor(image_ir),
                name,
            )

    def __len__(self):
        return self.length
def toString(num):
    string = str(num)
    while (len(string) < 4):
        string = "0" + string
    return string

def gaussian_noise(images, sigma):
    """sigma: 噪声标准差""" #默认0.01,范围[0,1]
    sigma2 = sigma**2 #/ (255 ** 2)   # 噪声方差
    images_noisy = np.zeros_like(images)
    for ii in range(images.shape[0]):
        image = images[ii]
        # 使用skimage中的函数增加噪音
        noise_im = random_noise(image, mode="gaussian", var=sigma2, clip=True)
        images_noisy[ii] = noise_im
    return images_noisy
class ImageDataset_1(Dataset):

    def __init__(self, infrared_dataroot, visible_dataroot,label_dataroot,fusion_dataroot, image_size):
        """
        looking at the "clean" subfolder for images, might change to "final" later
        root_dir -> path to the location where the "training" folder is kept inside the MPI folder
        """
        self.infrared_dataroot = infrared_dataroot
        self.visible_dataroot=visible_dataroot
        self.label_dataroot=label_dataroot
        self.fusion_dataroot = fusion_dataroot
        self.image_size = image_size
        self.total_image = []

        for item in os.listdir(os.path.join(self.infrared_dataroot)):

            print('It is now processing {} !'.format(item))
            source_img_dir = os.path.join(self.infrared_dataroot, item)
            source_image_list = os.listdir(os.path.join(source_img_dir))
            source_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            target_image_dir = os.path.join(self.visible_dataroot, item)
            target_image_list = os.listdir(os.path.join(target_image_dir))
            target_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            label_image_dir = os.path.join(self.label_dataroot, item)
            label_image_list = os.listdir(os.path.join(label_image_dir))
            label_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            fusion_image_dir = os.path.join(self.fusion_dataroot, item)
            fusion_image_list = os.listdir(os.path.join(fusion_image_dir))
            fusion_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            #print('target_image_list',target_image_list)
            #tmp_image = (target_image_list, source_image_list)
            tmp_len = len(source_image_list) - 1
            for i in range(tmp_len):
                target_img = os.path.join(target_image_dir, target_image_list[i])
                source_img = os.path.join(source_img_dir, source_image_list[i])
                label_img = os.path.join(label_image_dir, label_image_list[i])
                fusion_img = os.path.join(fusion_image_dir, fusion_image_list[i])
                tmp_image = ( source_img, target_img, label_img, fusion_img)
                self.total_image.append(tmp_image)
        self.lens = len(self.total_image)
        self.transform1 = transforms.Compose([
            transforms.CenterCrop(self.image_size)])
        self.transform = transforms.Compose([
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor()])
        self.transform2 = transforms.Compose([
            transforms.ToTensor()])

    def __len__(self):
        return self.lens

    def __getitem__(self, i):
        """
        idx must be between 0 to len-1
        assuming flow[0] contains flow in x direction and flow[1] contains flow in y
        """
        image_path1 = self.total_image[i][0]
        image_path2 = self.total_image[i][1]
        image_path3 = self.total_image[i][2]
        image_path4 = self.total_image[i][3]
        # print('image_path is ',image_path1)
        # print('backward_flow_path ',backward_flow_path)
        # print('consistency_path ',consistency_path)
        img1 = Image.open(image_path1).convert('L')
        img2 = Image.open(image_path2).convert('L')
        img3 = Image.open(image_path3).convert('L')
        img4 = Image.open(image_path4).convert('L')
        img_pri = self.transform1(img2.copy())
        img_pet =self.transform1(img1.copy())
        # size = [x for x in range(1, 256) if x % 2 == 0]
        h=32
        w=32
        h1 = 32
        w1=32
        # h = size[random.randint(0, len(size) - 1)]
        # w = size[random.randint(0, len(size) - 1)]
        # h1 = size[random.randint(0, len(size) - 1)]
        # w1 = size[random.randint(0, len(size) - 1)]
        x_, y_ = random.randint(1, 256), random.randint(1, 256)
        x1_, y1_ = random.randint(1, 64), random.randint(1, 64)
        box = (x_, y_, x_ + h, y_ + w)
        box1 = (x1_, y1_, x1_ + h1, y1_ + w1)
        cropImg_pri = img_pri.crop(box)
        cropImg_pet = img_pet.crop(box1)
        pri_cA, (pri_cH, pri_cV, pri_cD) = dwt2(cropImg_pri, 'haar')  # dwt2函数第二个参数指定小波基
        cropImg_pri_1 = idwt2((pri_cA , (pri_cH*0, pri_cV*0, pri_cD*0)), 'haar')
        cropImg_pri = cropImg_pri - cropImg_pri_1
        cropImg_pri = Image.fromarray(cropImg_pri)
        cropImg_pri = cropImg_pri.resize((h, w))
        pri_cA, (pri_cH, pri_cV, pri_cD) = dwt2(cropImg_pet, 'haar')  # dwt2函数第二个参数指定小波基
        cropImg_pri_2 = idwt2((pri_cA , (pri_cH*0, pri_cV*0, pri_cD*0)), 'haar')
        cropImg_pet = cropImg_pet - cropImg_pri_2
        cropImg_pet = Image.fromarray(cropImg_pet)
        cropImg_pet = cropImg_pet.resize((h, w))
        # cropImg_pet = np.array(cropImg_pet) / 255
        # cropImg_pet = np.clip((np.power(cropImg_pet, random.uniform(1, 4)) * 255), 0, 255)
        # cropImg_pet = Image.fromarray(cropImg_pet)
        img_pri.paste(cropImg_pri, box)
        img_pet.paste(cropImg_pet, box1)

        img_y = self.transform(img2)
        img_pri =  self.transform2(img_pri)
        # img_pri = self.transform(img_pri)
        img_1 = self.transform2(img_pet)
        # img_1 = self.transform1(img1)
        # noise=random_noise(np.array(img_1), mode="gaussian", var=0.01, clip=True)
        # img_1= noise.astype('float32')
        # img_1 =  self.transform2(img_1)
        img1= self.transform(img1)
        img3 = self.transform(img3)
        img4 = self.transform(img4)
        save_image(img1.cpu(), os.path.join('./outputs/VIFiv/', "i.png"))
        save_image(img_y.cpu(), os.path.join('./outputs/VIFiv/', "v.png"))
        save_image(img_1.cpu(), os.path.join('./outputs/VIFiv/', "i_n.png"))
        save_image(img_pri.cpu(), os.path.join('./outputs/VIFiv/', "v_f.png"))
        # mask is numpy and shape is HXWX3
        # img_flow = Image.fromarray(np.uint8(flow))
        # this is for transpose.
        # [3,400,640] [3,400,640] [3,400,640],[ 2, 400, 640]
        return (img1,img_1, img_y,img_pri,img3,img4)#infrared, infrared_noise,visible, visible_dwt,label,fusion
class ImageDataset_2(Dataset):

    def __init__(self, infrared_dataroot, visible_dataroot,label_dataroot,fusion_dataroot, image_size):
        """
        looking at the "clean" subfolder for images, might change to "final" later
        root_dir -> path to the location where the "training" folder is kept inside the MPI folder
        """
        self.infrared_dataroot = infrared_dataroot
        self.visible_dataroot=visible_dataroot
        self.label_dataroot=label_dataroot
        self.fusion_dataroot = fusion_dataroot
        self.image_size = image_size
        self.total_image = []

        for item in os.listdir(os.path.join(self.infrared_dataroot)):

            print('It is now processing {} !'.format(item))
            source_img_dir = os.path.join(self.infrared_dataroot, item)
            source_image_list = os.listdir(os.path.join(source_img_dir))
            source_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            target_image_dir = os.path.join(self.visible_dataroot, item)
            target_image_list = os.listdir(os.path.join(target_image_dir))
            target_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            label_image_dir = os.path.join(self.label_dataroot, item)
            label_image_list = os.listdir(os.path.join(label_image_dir))
            label_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            fusion_image_dir = os.path.join(self.fusion_dataroot, item)
            fusion_image_list = os.listdir(os.path.join(fusion_image_dir))
            fusion_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            #print('target_image_list',target_image_list)
            #tmp_image = (target_image_list, source_image_list)
            tmp_len = len(source_image_list) - 1
            for i in range(tmp_len):
                target_img = os.path.join(target_image_dir, target_image_list[i])
                source_img = os.path.join(source_img_dir, source_image_list[i])
                label_img = os.path.join(label_image_dir, label_image_list[i])
                fusion_img = os.path.join(fusion_image_dir, fusion_image_list[i])
                tmp_image = ( source_img, target_img, label_img, fusion_img)
                self.total_image.append(tmp_image)
        self.lens = len(self.total_image)
        self.transform1 = transforms.Compose([
            transforms.Resize(self.image_size)])
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor()])
        self.transform2 = transforms.Compose([
            transforms.ToTensor()])

    def __len__(self):
        return self.lens

    def __getitem__(self, i):
        """
        idx must be between 0 to len-1
        assuming flow[0] contains flow in x direction and flow[1] contains flow in y
        """
        image_path1 = self.total_image[i][0]
        image_path2 = self.total_image[i][1]
        image_path3 = self.total_image[i][2]
        image_path4 = self.total_image[i][3]
        # print('image_path is ',image_path1)
        # print('backward_flow_path ',backward_flow_path)
        # print('consistency_path ',consistency_path)
        img1 = Image.open(image_path1).convert('L')
        img2 = Image.open(image_path2).convert('L')
        img3 = Image.open(image_path3).convert('L')
        img4 = Image.open(image_path4).convert('L')
        img2 = self.transform(img2)
        img1 = self.transform(img1)
        img3 = self.transform(img3)
        img4 = self.transform(img4)
        return (img1, img2, img3, img4)#infrared, visible, label,fusion
class ImageDataset(Dataset):

    def __init__(self, infrared_dataroot, visible_dataroot, image_size):
        """
        looking at the "clean" subfolder for images, might change to "final" later
        root_dir -> path to the location where the "training" folder is kept inside the MPI folder
        """
        self.infrared_dataroot = infrared_dataroot
        self.visible_dataroot=visible_dataroot
        self.image_size = image_size
        self.total_image = []

        for item in os.listdir(os.path.join(self.infrared_dataroot)):

            print('It is now processing {} !'.format(item))
            source_img_dir = os.path.join(self.infrared_dataroot, item)
            source_image_list = os.listdir(os.path.join(source_img_dir))
            source_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            target_image_dir = os.path.join(self.visible_dataroot, item)
            target_image_list = os.listdir(os.path.join(target_image_dir))
            target_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            #print('target_image_list',target_image_list)
            #tmp_image = (target_image_list, source_image_list)
            tmp_len = len(source_image_list) - 1
            for i in range(tmp_len):
                target_img = os.path.join(target_image_dir, target_image_list[i])
                source_img = os.path.join(source_img_dir, source_image_list[i])
                tmp_image = (target_img, source_img)
                self.total_image.append(tmp_image)
        self.lens = len(self.total_image)
        self.transform = transforms.Compose([
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor()])

    def __len__(self):
        return self.lens

    def __getitem__(self, i):
        """
        idx must be between 0 to len-1
        assuming flow[0] contains flow in x direction and flow[1] contains flow in y
        """
        image_path1 = self.total_image[i][0]
        image_path2 = self.total_image[i][1]
        # print('image_path is ',image_path1)
        # print('backward_flow_path ',backward_flow_path)
        # print('consistency_path ',consistency_path)
        img1 = Image.open(image_path1)
        img2 = Image.open(image_path2)
        img1 = self.transform(img1)
        img2 = self.transform(img2)
        # mask is numpy and shape is HXWX3
        # img_flow = Image.fromarray(np.uint8(flow))
        # this is for transpose.
        # [3,400,640] [3,400,640] [3,400,640],[ 2, 400, 640]
        return (img1, img2)


if __name__ == "__main__":
    image = ImageDataset()
    print('data lens', len(image))
    dataloader = torch.utils.data.DataLoader(image, batch_size=1)
    for index, item in enumerate(dataloader):
        print(index)
        print(item[0].shape)
        print(item[1].shape)




