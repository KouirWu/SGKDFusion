import argparse
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import os
from models import sgkdfusion
from tqdm import tqdm
from PIL import Image
from torchvision.datasets import ImageFolder
from input_data import ImageDataset,Fusion_dataset
from pytorch_ssim import ssim
import time
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from project_paths import (
    MEDICAL_CHECKPOINT_DIR,
    MEDICAL_OUTPUT_DIR,
    MEDICAL_SOURCE_1_DIR,
    MEDICAL_SOURCE_2_DIR,
)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
torch.cuda.set_device(0)

parser = argparse.ArgumentParser()
parser.add_argument("--infrared_dataroot", default=str(MEDICAL_SOURCE_1_DIR), type=str)
parser.add_argument("--visible_dataroot", default=str(MEDICAL_SOURCE_2_DIR), type=str)
parser.add_argument("--batch_size", type=int, default=1)
parser.add_argument("--output_root", default=str(MEDICAL_OUTPUT_DIR), type=str)
parser.add_argument("--image_size", type=int, default=[128, 128])
parser.add_argument("--epoch", type=int, default=1)
parser.add_argument("--lr", type=float, default=0.0001) 
parser.add_argument("--checkpoint_dir", type=str, default=str(MEDICAL_CHECKPOINT_DIR))
parser.add_argument("--model_name", type=str, default="SGKDFusion.pth", help="训练好的模型文件名")
parser.add_argument("--save_intermediate", action="store_true", help="是否保存中间结果（红外、可见光图像）")
parser.add_argument("--verbose", action="store_true", help="显示详细输出信息")

if __name__ == "__main__":
    opt = parser.parse_args()
    
    # 创建必要的目录
    if not os.path.exists(opt.checkpoint_dir):
        os.makedirs(opt.checkpoint_dir)
    if not os.path.exists(opt.output_root):
        os.makedirs(opt.output_root)
    
    device = torch.device('cuda:0')
    
    # 加载学生网络模型（与train.py中相同的结构）
    net = sgkdfusion.SGKDFusion(upscale=1, in_chans=1, img_size=opt.image_size, Ex_depths=[2], window_size=8,
                img_range=1., Fusion_depths=[2], Re_depths=[2], embed_dim=20, Ex_num_heads=[4], Fusion_num_heads=[4,4], Re_num_heads=[4,4],
                mlp_ratio=2, upsampler=None, resi_connection='1conv').cuda()
    
    # 加载训练好的模型权重
    model_path = os.path.join(opt.checkpoint_dir, opt.model_name)
    if os.path.exists(model_path):
        net.load_state_dict(torch.load(model_path))
        print(f"成功加载模型: {model_path}")
    else:
        print(f"错误: 未找到模型文件 {model_path}")
        exit(1)
    
    net.eval()
    
    # 创建测试数据集
    test_dataset = Fusion_dataset('val', ir_path=opt.infrared_dataroot, vi_path=opt.visible_dataroot)
    test_loader = DataLoader(
        dataset=test_dataset,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
    )
    
    print(f"开始测试，共 {len(test_loader)} 张图像")
    
    # 测试循环
    total_time = 0
    with torch.no_grad():
        for it, (images_vis, images_ir, name) in enumerate(tqdm(test_loader, desc="测试进度")):
            visible = images_vis.to(device)
            infrared = images_ir.to(device)
            
            start = time.time()
            
            # 对于RGB图像，分别处理每个通道
            if visible.shape[1] == 3:  # RGB图像
                fused_img1, _ = net(infrared[:, 0:1, :, :], visible[:, 0:1, :, :])
                fused_img2, _ = net(infrared[:, 1:2, :, :], visible[:, 1:2, :, :])
                fused_img3, _ = net(infrared[:, 2:3, :, :], visible[:, 2:3, :, :])
                fused_img = torch.cat([torch.cat([fused_img1, fused_img2], dim=1), fused_img3], dim=1)
            else:  # 灰度图像
                fused_img, _ = net(infrared, visible)
            
            # 保存融合结果
            output_path = os.path.join(opt.output_root, name[0])
            save_image(fused_img.cpu(), output_path)
            
            # 可选：保存中间结果
            if opt.save_intermediate:
                ir_path = os.path.join(opt.output_root, f"ir_{name[0]}")
                vis_path = os.path.join(opt.output_root, f"vis_{name[0]}")
                save_image(infrared.cpu(), ir_path)
                save_image(visible.cpu(), vis_path)
            
            end = time.time()
            process_time = end - start
            total_time += process_time
            
            if opt.verbose:
                print(f'图像 {name[0]} 处理完成，耗时: {process_time:.4f}s')
    
    avg_time = total_time / len(test_loader)
    print(f"测试完成！")
    print(f"总处理时间: {total_time:.2f}s")
    print(f"平均每张图像处理时间: {avg_time:.4f}s")
    print(f"结果保存在: {opt.output_root}")
