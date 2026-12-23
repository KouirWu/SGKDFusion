# SGKDFusion

Main training and testing code for SGKDFusion.

## Installation

Use Python 3.11 or newer with a CUDA-enabled PyTorch and its matching Torchvision version.

```bash
python -m pip install -r requirements.txt
```

## Training

Pass two folders of paired CT and MRI images with matching file names and the two teacher checkpoints. Supply a local copy of the VGG-16 weights.

```bash
python train.py \
  --ct_dataroot data/train/CT --mri_dataroot data/train/MRI \
  --teacher_checkpoint weights/10000_E.pth \
  --teacher2_checkpoint weights/fusion_ctmri_std_ssim_hdc_dwt.pth \
  --vgg_checkpoint weights/vgg16-397923af.pth \
  --checkpoint_dir checkpoints/medical --output_dir outputs/train
```

The training entry writes `SGKDFusion.pth` to the selected checkpoint directory.

## Testing

```bash
python test.py \
  --infrared_dataroot data/test/A --visible_dataroot data/test/B \
  --checkpoint_dir checkpoints/medical --model_name SGKDFusion.pth \
  --output_root outputs/test
```

For an existing checkpoint, pass its original filename with `--model_name`.

## Third-party code

The training code uses [SwinFusion](https://github.com/Linfeng-Tang/SwinFusion) and [M4FNet](https://github.com/DZSYUNNAN/medicalimagefusion) as teachers. The student and its routing implementation build on [SwinIR](https://github.com/JingyunLiang/SwinIR) and [BiFormer](https://github.com/rayleizhu/BiFormer). The original attribution and license notices remain in the source files.
