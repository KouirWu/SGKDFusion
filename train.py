import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torchvision.models import vgg16

from models import fusion_model, sgkdfusion, network_swinfusion1
from input_data_fixed import ImageDataset_1
from pytorch_ssim import VIDLoss, ssim
from ssim import TripletLoss
from PerceptualLoss import LossNetwork
from project_paths import SGKDFUSION_DIR, MEDICAL_CHECKPOINT_DIR

MODEL_FILENAME = 'SGKDFusion.pth'
LOSS_NAMES = ('mse_kd', 'ssim_kd', 'vid', 'contrastive', 'triplet')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ct_dataroot', required=True)
    parser.add_argument('--mri_dataroot', required=True)
    parser.add_argument('--teacher_checkpoint', required=True)
    parser.add_argument('--teacher2_checkpoint', required=True)
    parser.add_argument('--teacher_mode', choices=('swin', 'm4f', 'dual'), default='dual')
    parser.add_argument('--student_variant', choices=('standard', 'gated', 'routing', 'dmcra'), default='dmcra')
    parser.add_argument('--vgg_checkpoint', default=str(SGKDFUSION_DIR.parent / 'checkpoint' / 'vgg16-397923af.pth'))
    parser.add_argument('--checkpoint_dir', default=str(MEDICAL_CHECKPOINT_DIR))
    parser.add_argument('--output_dir', default=str(SGKDFUSION_DIR / 'outputs' / 'medical'))
    parser.add_argument('--batch_size', type=int, default=10)
    parser.add_argument('--image_size', type=int, nargs=2, default=[128, 128])
    parser.add_argument('--epoch', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--cache_teachers', action='store_true', help='将固定训练图块及冻结教师输出缓存到 GPU')
    parser.add_argument('--max_steps', type=int, default=0, help='仅用于短程验证；0 表示完整训练')
    parser.add_argument('--experiment_name', default='baseline')
    for name in LOSS_NAMES:
        parser.add_argument('--w_' + name, type=float, default=1.0)
    args = parser.parse_args()
    weights = [getattr(args, 'w_' + name) for name in LOSS_NAMES]
    if min(weights) < 0 or not all(np.isfinite(weights)) or not any(weights):
        parser.error('损失权重必须有限、非负，且至少一项非零')
    if min(args.batch_size, args.epoch, args.lr) <= 0 or args.max_steps < 0 or args.num_workers < 0:
        parser.error('batch_size、epoch、lr 必须为正；max_steps、num_workers 不能为负')
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def build_student(image_size=(128, 128), variant='dmcra'):
    if variant not in ('standard', 'gated', 'routing', 'dmcra'):
        raise ValueError(f'Unknown student variant: {variant}')
    student = sgkdfusion.SGKDFusion(
        upscale=1, in_chans=1, img_size=list(image_size), Ex_depths=[2], window_size=8,
        img_range=1., Fusion_depths=[2], Re_depths=[2], embed_dim=20,
        Ex_num_heads=[4], Fusion_num_heads=[4, 4], Re_num_heads=[4, 4],
        mlp_ratio=2, upsampler=None, resi_connection='1conv',
    )
    student.gated_fusion = variant in ('gated', 'dmcra')
    if variant in ('standard', 'gated'):
        # 先构造同一骨架，保持两种结构的共有层初始化一致。
        with torch.random.fork_rng(devices=[]):
            for block in student.modules():
                if isinstance(block, sgkdfusion.SwinTransformerBlock):
                    block.attn = sgkdfusion.WindowAttention(block.dim,
                        window_size=(block.window_size, block.window_size), num_heads=block.num_heads)
                    block.attn.apply(student._init_weights)
    return student


def build_optimizer(student, vid_losses, lr):
    parameters = list(student.parameters())
    for loss in vid_losses:
        parameters.extend(loss.parameters())
    return torch.optim.Adam((p for p in parameters if p.requires_grad), lr=lr)


def freeze(model):
    return model.eval().requires_grad_(False)


@torch.no_grad()
def build_teacher_cache(dataset, teacher, teacher2, batch_size, num_workers, device):
    # 仅用于已离线增强的固定图块；在线随机增强不能复用逐图教师输出。
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=device.type == 'cuda',
        generator=torch.Generator().manual_seed(0), worker_init_fn=seed_worker)
    cache, offset = None, 0
    for ct, mri in loader:
        ct, mri = ct.to(device), mri.to(device)
        values = (ct, mri)
        if teacher is not None:
            values += tuple(teacher(mri, ct))
        if teacher2 is not None:
            values += tuple(teacher2(ct, mri))
        if len(values) == 2:
            raise ValueError('At least one teacher is required')
        if cache is None:
            cache = tuple(value.new_empty((len(dataset), *value.shape[1:])) for value in values)
        for target, value in zip(cache, values):
            if not torch.isfinite(value).all():
                raise FloatingPointError('教师缓存包含 NaN/Inf')
            target[offset:offset + len(ct)].copy_(value)
        offset += len(ct)
    if offset != len(dataset) or cache is None:
        raise ValueError('教师缓存数据不完整')
    return cache


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def file_hash(path):
    with open(path, 'rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def atomic_save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def calculate_contrastive_loss_kd(student_output, teacher_outputs, infrared, visible, loss_network):
    # VGG 已冻结且无随机层：两项教师损失共享学生和源图特征，保留原来的两个比值。
    student_features = loss_network.output_features(student_output.repeat(1, 3, 1, 1))

    def distance(target):
        with torch.no_grad():
            target_features = loss_network.output_features(target.repeat(1, 3, 1, 1))
        return sum(torch.nn.functional.mse_loss(a, b) for a, b in zip(student_features, target_features)) / len(student_features)

    negative = distance(infrared) + distance(visible)
    return sum(distance(teacher) / (negative + 1e-7) for teacher in teacher_outputs)


def calculate_triplet_loss_kd(student_output, teacher_output, infrared, visible):
    criterion = TripletLoss(alpha=0.2)
    return criterion(student_output, teacher_output, infrared) + criterion(student_output, teacher_output, visible)


def compute_losses(opt, fused, mid, teacher_outputs, ct, mri, vid_losses, loss_network):
    if len(teacher_outputs) not in (1, 2):
        raise ValueError('Expected one or two teachers')
    # 双教师保持原来的求和；单教师乘 2，固定教师监督总系数。
    teacher_scale = 2.0 / len(teacher_outputs)
    outputs = tuple(output for output, _ in teacher_outputs)
    losses = {name: fused.new_zeros(()) for name in LOSS_NAMES}
    if opt.w_mse_kd:
        # 保留旧实验定义：这个历史参数名对应的是 L1，不能静默换成 MSE。
        losses['mse_kd'] = teacher_scale * sum(torch.nn.functional.l1_loss(fused, output) for output in outputs)
    if opt.w_ssim_kd:
        losses['ssim_kd'] = 1 - ssim(fused, ct, mri)
    if opt.w_vid:
        if len(vid_losses) != len(teacher_outputs):
            raise ValueError('Each teacher requires its own VID module')
        losses['vid'] = teacher_scale * sum(loss(mid, features)
            for loss, (_, features) in zip(vid_losses, teacher_outputs))
    if opt.w_contrastive:
        losses['contrastive'] = teacher_scale * calculate_contrastive_loss_kd(fused, outputs, ct, mri, loss_network)
    if opt.w_triplet:
        losses['triplet'] = teacher_scale * sum(calculate_triplet_loss_kd(fused, teacher, ct, mri) for teacher in outputs)
    return losses, sum(getattr(opt, 'w_' + name) * loss for name, loss in losses.items())


def main():
    opt = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA 不可用')
    torch.set_num_threads(6)
    torch.cuda.set_device(0)
    seed_everything(opt.seed)
    checkpoint_dir, output_dir = Path(opt.checkpoint_dir), Path(opt.output_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(checkpoint_dir.glob('*.pth')) or (checkpoint_dir / 'config.json').exists():
        raise FileExistsError(f'拒绝覆盖已有实验: {checkpoint_dir}')
    dataset = ImageDataset_1(opt.ct_dataroot, opt.mri_dataroot, [64, 64])
    dataset.total_image.sort()
    if not len(dataset) or any(Path(a).name != Path(b).name for a, b in dataset.total_image):
        raise ValueError('训练数据为空或 CT/MRI 文件名不匹配')
    generator = torch.Generator().manual_seed(opt.seed)
    student = build_student(opt.image_size, opt.student_variant).cuda().train()
    initial_hash = state_hash(student)
    teacher = None
    if opt.teacher_mode in ('swin', 'dual'):
        teacher = network_swinfusion1.SwinFusion(upscale=1, in_chans=1, img_size=opt.image_size,
            window_size=8, img_range=1., depths=[6, 6, 6, 6], embed_dim=60,
            num_heads=[6, 6, 6, 6], mlp_ratio=2, upsampler=None, resi_connection='1conv')
        state = torch.load(opt.teacher_checkpoint, map_location='cpu', weights_only=True)
        teacher.load_state_dict(state.get('params', state), strict=True)
        teacher = freeze(teacher.cuda())
    teacher2 = None
    if opt.teacher_mode in ('m4f', 'dual'):
        teacher2 = fusion_model.Fusion_HDC_DWT_Net()
        teacher2.load_state_dict(torch.load(opt.teacher2_checkpoint, map_location='cpu', weights_only=True), strict=True)
        teacher2 = freeze(teacher2.cuda())
    teacher_count = int(teacher is not None) + int(teacher2 is not None)
    vid_losses = torch.nn.ModuleList()
    if opt.w_vid:
        if teacher is not None:
            vid_losses.append(VIDLoss(20, 40, 60))
        if teacher2 is not None:
            vid_losses.append(VIDLoss(20, 48, 64))
        vid_losses.cuda()
    initial_vid_hash = state_hash(vid_losses)
    optimizer = build_optimizer(student, vid_losses, opt.lr)
    loss_network = None
    if opt.w_contrastive:
        vgg = vgg16(weights=None)
        vgg.load_state_dict(torch.load(opt.vgg_checkpoint, map_location='cpu', weights_only=True), strict=True)
        loss_network = freeze(LossNetwork(vgg.features[:16]).cuda())
        del vgg
    cache, cache_seconds, cache_mib = None, 0., 0.
    if opt.cache_teachers:
        print('CACHE: computing frozen teacher outputs once for all training pairs', flush=True)
        cache_started = time.monotonic()
        cache = build_teacher_cache(dataset, teacher, teacher2, opt.batch_size, opt.num_workers, torch.device('cuda'))
        torch.cuda.synchronize()
        cache_seconds = time.monotonic() - cache_started
        cache_mib = sum(value.numel() * value.element_size() for value in cache) / 1024 ** 2
        del teacher, teacher2
        torch.cuda.empty_cache()
        print(f'CACHE: ready, {cache_mib:.1f} MiB, {cache_seconds:.2f} seconds', flush=True)
    loader = torch.utils.data.DataLoader(range(len(dataset)) if cache is not None else dataset,
        batch_size=opt.batch_size, num_workers=0 if cache is not None else opt.num_workers,
        shuffle=True, pin_memory=cache is None, generator=generator, worker_init_fn=seed_worker)
    # 分支构造消耗的随机数不同；重置训练随机数并使用独立的采样生成器。
    seed_everything(opt.seed)
    config = dict(vars(opt), train_pairs=len(dataset), initial_student_sha256=initial_hash,
        teacher_cache_mib=cache_mib, teacher_cache_seconds=cache_seconds,
        initial_vid_sha256=initial_vid_hash,
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), mse_kd_definition='2 / teacher_count * sum(L1(student,teacher))',
        teacher_loss_scale=2.0 / teacher_count,
        student_parameters=sum(p.numel() for p in student.parameters()),
        student_modules={name: sum(type(module).__name__ == name for module in student.modules())
            for name in ('WindowAttention', 'BiLevelRoutingAttention', 'Cross_WindowAttention')},
        teacher_sha256=file_hash(opt.teacher_checkpoint) if opt.teacher_mode in ('swin', 'dual') else None,
        teacher2_sha256=file_hash(opt.teacher2_checkpoint) if opt.teacher_mode in ('m4f', 'dual') else None,
        vgg_sha256=file_hash(opt.vgg_checkpoint) if opt.w_contrastive else None)
    atomic_json(checkpoint_dir / 'config.json', config)
    print(json.dumps(config, ensure_ascii=False), flush=True)
    step, started = 0, time.monotonic()
    columns = ['epoch', 'step', *LOSS_NAMES, 'total', 'seconds', 'peak_gpu_mib']
    with (output_dir / 'losses.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, opt.epoch + 1):
            totals = dict.fromkeys((*LOSS_NAMES, 'total'), 0.)
            images = 0
            for index, batch in enumerate(loader, 1):
                if cache is not None:
                    indices = batch.cuda(non_blocking=True)
                    ct, mri, *targets = (value[indices] for value in cache)
                    teacher_outputs = tuple(zip(targets[::2], targets[1::2]))
                else:
                    ct, mri = (value.cuda(non_blocking=True) for value in batch)
                    with torch.no_grad():
                        teacher_outputs = ()
                        if teacher is not None:
                            teacher_outputs += (teacher(mri, ct),)
                        if teacher2 is not None:
                            teacher_outputs += (teacher2(ct, mri),)
                optimizer.zero_grad(set_to_none=True)
                fused, mid = student(ct, mri)
                losses, total = compute_losses(opt, fused, mid, teacher_outputs, ct, mri, vid_losses, loss_network)
                if not torch.isfinite(total):
                    raise FloatingPointError(f'非有限损失: epoch={epoch}, step={step + 1}')
                total.backward()
                parameters = [p for group in optimizer.param_groups for p in group['params']]
                # 无截断，只检查梯度，避免把 NaN/Inf 写入正式模型。
                torch.nn.utils.clip_grad_norm_(parameters, float('inf'), error_if_nonfinite=True)
                optimizer.step()
                step += 1
                values = {name: float(value.detach()) for name, value in losses.items()}
                values['total'] = float(total.detach())
                for name, value in values.items():
                    totals[name] += value * ct.shape[0]
                images += ct.shape[0]
                row = dict(epoch=epoch, step=step, **values, seconds=round(time.monotonic() - started, 2),
                    peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1))
                writer.writerow(row)
                if index == 1 or index % 50 == 0:
                    handle.flush()
                    print(f'epoch {epoch}/{opt.epoch}, batch {index}/{len(loader)}, ' + json.dumps(values), flush=True)
                    atomic_json(output_dir / 'progress.json', dict(row, status='training', batches_per_epoch=len(loader)))
                if opt.max_steps and step >= opt.max_steps:
                    break
            handle.flush()
            atomic_save(checkpoint_dir / MODEL_FILENAME, student.state_dict())
            atomic_save(checkpoint_dir / 'training_state.pt', {
                'student': student.state_dict(), 'vid_losses': vid_losses.state_dict(),
                'optimizer': optimizer.state_dict(), 'epoch': epoch, 'step': step, 'config': config,
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all(),
                'loader_rng': generator.get_state(),
            })
            summary = dict(epoch=epoch, step=step, **{name: value / images for name, value in totals.items()},
                seconds=round(time.monotonic() - started, 2), status='training', images=images)
            atomic_json(output_dir / 'progress.json', summary)
            print('EPOCH ' + json.dumps(summary), flush=True)
            if opt.max_steps and step >= opt.max_steps:
                break
    summary['status'] = 'smoke_complete' if opt.max_steps else 'complete'
    atomic_json(output_dir / 'progress.json', summary)


if __name__ == '__main__':
    main()
