#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复后的input_data.py文件
主要修改：支持直接包含图片文件的目录结构
"""

import os
import re
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from skimage.util import random_noise

def add_noise(images, sigma2=0.01):
    """
    为图像添加噪声
    """
    images_noisy = np.zeros_like(images)
    for ii in range(images.shape[0]):
        image = images[ii]
        # 使用skimage中的函数增加噪音
        noise_im = random_noise(image, mode="gaussian", var=sigma2, clip=True)
        images_noisy[ii] = noise_im
    return images_noisy

class ImageDataset_1(Dataset):
    """修复后的ImageDataset_1类，支持直接包含图片文件的目录结构"""

    def __init__(self, infrared_dataroot, visible_dataroot, image_size):
        """
        初始化数据集
        Args:
            infrared_dataroot: CT图像目录
            visible_dataroot: MRI图像目录  
            image_size: 图像尺寸
        """
        self.infrared_dataroot = infrared_dataroot
        self.visible_dataroot = visible_dataroot
        self.image_size = image_size
        self.total_image = []

        # 检查目录结构：如果直接包含图片文件，则直接处理；如果包含子目录，则遍历子目录
        ct_items = os.listdir(os.path.join(self.infrared_dataroot))
        
        # 检查第一个项目是文件还是目录
        if ct_items and os.path.isfile(os.path.join(self.infrared_dataroot, ct_items[0])):
            # 直接包含图片文件的情况
            print('Processing images directly from CT and MRI directories...')
            source_image_list = [f for f in ct_items if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
            source_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            
            mri_items = os.listdir(os.path.join(self.visible_dataroot))
            target_image_list = [f for f in mri_items if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
            target_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
            
            
            # 设置目录路径为根目录
            source_img_dir = self.infrared_dataroot
            target_image_dir = self.visible_dataroot
            
            # 验证图像列表长度并确保配对
            print(f'CT图像数量: {len(source_image_list)}')
            print(f'MRI图像数量: {len(target_image_list)}')
            
            # 使用最小的列表长度来避免索引越界
            min_len = len(source_image_list)
            if len(target_image_list) < min_len:
                min_len = len(target_image_list)
            
            print(f'使用最小长度: {min_len}')
            
            # 确保图像按文件名正确配对
            for i in range(min_len):
                # 检查文件名是否匹配（去掉扩展名）
                ct_name = os.path.splitext(source_image_list[i])[0]
                mri_name = os.path.splitext(target_image_list[i])[0]
                
                if ct_name != mri_name:
                    print(f'警告: 文件名不匹配 - CT: {ct_name}, MRI: {mri_name}')
                
                target_img = os.path.join(target_image_dir, target_image_list[i])
                source_img = os.path.join(source_img_dir, source_image_list[i])
                tmp_image = (source_img, target_img)
                self.total_image.append(tmp_image)
        else:
            # 包含子目录的情况（原始逻辑）
            for item in ct_items:
                print('It is now processing {} !'.format(item))
                source_img_dir = os.path.join(self.infrared_dataroot, item)
                source_image_list = os.listdir(os.path.join(source_img_dir))
                source_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
                target_image_dir = os.path.join(self.visible_dataroot, item)
                target_image_list = os.listdir(os.path.join(target_image_dir))
                target_image_list.sort(key=lambda x: str(re.split('\.|\_', x)[1]))
                # 验证图像列表长度并确保配对
                print(f'子目录 {item} - CT图像数量: {len(source_image_list)}')
                print(f'子目录 {item} - MRI图像数量: {len(target_image_list)}')
                
                # 使用最小的列表长度来避免索引越界
                min_len = len(source_image_list)
                if len(target_image_list) < min_len:
                    min_len = len(target_image_list)
                
                print(f'子目录 {item} - 使用最小长度: {min_len}')
                
                #print('target_image_list',target_image_list)
                #tmp_image = (target_image_list, source_image_list)
                for i in range(min_len):
                    target_img = os.path.join(target_image_dir, target_image_list[i])
                    source_img = os.path.join(source_img_dir, source_image_list[i])
                    tmp_image = (source_img, target_img)
                    self.total_image.append(tmp_image)
        
        self.lens = len(self.total_image)
        self.transform1 = transforms.Compose([
            transforms.CenterCrop(self.image_size)])
        self.transform = transforms.Compose([
            transforms.CenterCrop(self.image_size),
            transforms.ToTensor()])

    def __len__(self):
        return self.lens

    def __getitem__(self, index):
        source_img, target_img = self.total_image[index]
        
        # 加载图像
        source_image = Image.open(source_img).convert('L')
        target_image = Image.open(target_img).convert('L')
        
        # 应用变换
        source_image = self.transform(source_image)
        target_image = self.transform(target_image)
        
        return source_image, target_image

# 为了保持兼容性，可以导入原始文件的其他类
try:
    from input_data import ImageDataset
except ImportError:
    # 如果无法导入，可以在这里定义其他需要的类
    pass
