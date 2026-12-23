"""Zero-shot SGKDFusion inference on registered SAR/optical or infrared/visible pairs."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
NET = HERE.parent
sys.path.insert(0, str(NET))
from train import build_student, freeze, seed_everything


def load_model(checkpoint):
    config = checkpoint.with_name('config.json')
    config = json.loads(config.read_text()) if config.is_file() else {}
    model = build_student(config.get('image_size', [128, 128]))
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(state.get('params', state), strict=True)
    return freeze(model)


def read_rgb(path):
    with Image.open(path) as image:
        if image.size != (256, 256):
            raise ValueError(f'Unexpected size: {path}')
        return np.asarray(image.convert('RGB'), dtype=np.float32).transpose(2, 0, 1) / 255


def read_infrared(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('L'), dtype=np.float32) / 255


def read_visible(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'), dtype=np.float32) / 255


COLOR_DATASETS = {'DroneVehicle'}


def band_folders(dataset):
    return ('IR', 'RGB') if dataset in COLOR_DATASETS else ('SAR', 'OPT')


@torch.inference_mode()
def run(data, out, checkpoint, names, device, color=False):
    dest = out / 'SGKDFusion'
    (dest / 'fused').mkdir(parents=True, exist_ok=True)
    manifest = {'method': 'SGKDFusion', 'pairs': []}
    model = load_model(checkpoint).to(device)
    for i, name in enumerate(names, start=1):
        if color:
            ir_path = data / 'IR' / f'{name}.png'
            rgb_path = data / 'RGB' / f'{name}.png'
            ir, rgb = read_infrared(ir_path), read_visible(rgb_path)
            if ir.shape != rgb.shape[:2]:
                raise ValueError(f'Size mismatch for {name}')
            ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
            x, y = [torch.from_numpy(np.ascontiguousarray(z))[None, None].to(device)
                    for z in (ir, ycrcb[..., 0])]
            fused_y = model(x, y)[0][0, 0].cpu().numpy()
            fused_ycbcr = ycrcb.copy()
            fused_ycbcr[..., 0] = fused_y
            result = cv2.cvtColor(fused_ycbcr, cv2.COLOR_YCrCb2RGB).transpose(2, 0, 1)
            expected = rgb.transpose(2, 0, 1).shape
            source_a, source_b = str(ir_path), str(rgb_path)
        else:
            sar = data / 'SAR' / f'{name}.png'
            opt = data / 'OPT' / f'{name}.png'
            a, b = read_rgb(sar), read_rgb(opt)
            # Fuse each color channel with the same student.
            x, y = [torch.from_numpy(np.ascontiguousarray(z[:, None])).to(device) for z in (a, b)]
            result = model(x, y)[0][:, 0].cpu().numpy()
            expected = a.shape
            source_a, source_b = str(sar), str(opt)
        if result.shape != expected or not np.isfinite(result).all():
            raise ValueError(f'Invalid SGKDFusion output for {name}')
        pixels = (result * 255 + 0.5).clip(0, 255).astype(np.uint8)
        fused = dest / 'fused' / f'{name}.png'
        Image.fromarray(pixels.transpose(1, 2, 0)).save(fused, compress_level=2)
        manifest['pairs'].append(dict(name=name, ct=source_a, mri=source_b, fused=str(fused),
            clipped_fraction=float(((result < 0) | (result > 1)).mean())))
        if i == 1 or i % 25 == 0:
            print(f'SGKDFusion: {i}/{len(names)}', flush=True)
    (dest / 'evaluation_manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=('SAR2Opt', 'WHU-OPT-SAR', 'DroneVehicle'))
    parser.add_argument('--input-dir', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    data = args.input_dir
    names = [p['name'] for p in json.loads((data / 'pairs.json').read_text())]
    assert names and len(set(names)) == len(names)
    for band in band_folders(args.dataset):
        assert set(names) == {p.stem for p in (data / band).glob('*.png')}, band
    seed_everything(44)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device, torch.__version__, flush=True)
    run(data, args.output_dir, args.checkpoint, names, device,
        color=args.dataset in COLOR_DATASETS)
