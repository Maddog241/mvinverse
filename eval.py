#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# ---
# Material evaluation script for MVInverse (Table 1 / InteriorVerse test).
# ---
"""Reproduce the material metrics reported in Table 1 of MVInverse.

This script evaluates a released MVInverse checkpoint on the InteriorVerse test
split and reports:
    Albedo:    PSNR, SSIM, LPIPS
    Material:  Metallic RMSE, Roughness RMSE (plus sRGB diagnostics)

Expected dataset layout:
    <dataset>/
        test.txt                      # one scene id per line
        data/<scene_id>/
            <frame>_im.exr            # linear RGB input
            <frame>_albedo.exr        # ground-truth albedo
            <frame>_material.exr      # R: roughness, G: metallic
            <frame>_mask.exr          # valid-region mask
            <frame>_depth.exr
            <frame>_normal.exr

The default evaluation protocol (Table 1) uses the valid-region masks defined
in `MaterialEvaluationDataset.__getitem__`. Use `--no_mask` only for ablation;
it is not the protocol used for the table.

Example (downloads the default Hugging Face checkpoint `maddog241/mvinverse`):
    python eval.py --dataset datasets/interiorverse --save_dir results/material_eval

Or evaluate a local checkpoint:
    python eval.py \\
        --ckpt path/to/checkpoint.pt \\
        --dataset datasets/interiorverse \\
        --save_dir results/material_eval \\
        --dump_per_sample
"""

import csv
import glob
import json
import os
from argparse import ArgumentParser
from pathlib import Path

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2
import numpy as np
import pyexr
import torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from metrics.loss_utils import psnr, rmse, ssim
from metrics.lpipsPyTorch.modules.lpips import LPIPS
from mvinverse.models.mvinverse import MVInverse


def linear_to_srgb_tensor(linear: torch.Tensor) -> torch.Tensor:
    """Linear RGB -> sRGB (approx. gamma 2.2), matching the training code."""
    linear = torch.clamp(linear, 0.0, 1.0)
    return linear ** (1 / 2.2)


class MaterialEvaluationDataset(Dataset):
    """InteriorVerse test-set loader for the Table 1 material protocol."""

    def __init__(self, dataset: str, use_mask: bool = True):
        self.dataset = dataset
        self.use_mask = use_mask
        self.test_split = os.path.join(self.dataset, "test.txt")
        if not os.path.isfile(self.test_split):
            raise FileNotFoundError(f"InteriorVerse test split not found: {self.test_split}")

        with open(self.test_split, "r") as f:
            test_scenes = [line.strip() for line in f if line.strip()]

        self.pairs = []
        for scene_idx in test_scenes:
            scene_dir = os.path.join(self.dataset, "data", scene_idx)
            if not os.path.isdir(scene_dir):
                raise FileNotFoundError(f"InteriorVerse scene directory not found: {scene_dir}")
            for image_path in sorted(glob.glob(os.path.join(scene_dir, "*_im.exr"))):
                idx = os.path.basename(image_path).removesuffix("_im.exr")
                albedo_path = os.path.join(os.path.dirname(image_path), f"{idx}_albedo.exr")
                material_path = os.path.join(os.path.dirname(image_path), f"{idx}_material.exr")
                if os.path.exists(albedo_path) and os.path.exists(material_path):
                    self.pairs.append((image_path, albedo_path, material_path))

        if not self.pairs:
            raise RuntimeError(
                f"No image/albedo/material pairs found under {self.dataset}. "
                "Check test.txt and the InteriorVerse directory layout."
            )
        print(
            f"[data] InteriorVerse test: scenes={len(test_scenes)} "
            f"image-albedo-material pairs={len(self.pairs)}",
            flush=True,
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, albedo_path, material_path = self.pairs[idx]

        image = pyexr.open(image_path).get().clip(0, 1)  # [H, W, 3], linear RGB
        albedo = pyexr.open(albedo_path).get().clip(0, 1)
        material_raw = pyexr.open(material_path).get()
        material = material_raw.clip(0, 1)

        # InteriorVerse material convention: R = roughness, G = metallic.
        metallic = material[:, :, 1:2]
        roughness = material[:, :, 0:1]

        H, W, _ = image.shape
        if albedo.shape[0] != H or albedo.shape[1] != W:
            raise ValueError(f"Image/albedo size mismatch: {image_path}")
        if metallic.shape[0] != H or metallic.shape[1] != W:
            raise ValueError(f"Image/material size mismatch: {image_path}")
        if roughness.shape[0] != H or roughness.shape[1] != W:
            raise ValueError(f"Image/material size mismatch: {image_path}")

        # Match the network resolution requirement (multiples of the patch size 14).
        new_H = H // 14 * 14
        new_W = W // 14 * 14
        image = cv2.resize(image, (new_W, new_H))
        albedo = cv2.resize(albedo, (new_W, new_H))
        metallic = cv2.resize(metallic, (new_W, new_H))
        roughness = cv2.resize(roughness, (new_W, new_H))

        if metallic.ndim == 2:
            metallic = metallic[..., np.newaxis]
        if roughness.ndim == 2:
            roughness = roughness[..., np.newaxis]

        image_t = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
        albedo_t = torch.from_numpy(np.ascontiguousarray(albedo)).permute(2, 0, 1).float()
        metallic_t = torch.from_numpy(np.ascontiguousarray(metallic)).permute(2, 0, 1).float()
        roughness_t = torch.from_numpy(np.ascontiguousarray(roughness)).permute(2, 0, 1).float()

        sample = {
            "image": image_t,
            "albedo": albedo_t,
            "metallic": metallic_t,
            "roughness": roughness_t,
        }

        if self.use_mask:
            base = image_path.removesuffix("_im.exr")
            mask_path = f"{base}_mask.exr"
            depth_path = f"{base}_depth.exr"
            normal_path = f"{base}_normal.exr"
            for required_path in (mask_path, depth_path, normal_path):
                if not os.path.isfile(required_path):
                    raise FileNotFoundError(
                        f"Masked Table 1 evaluation requires {required_path}; "
                        "use --no_mask only for ablation."
                    )

            mask = pyexr.open(mask_path).get()
            depth = pyexr.open(depth_path).get()
            normal = pyexr.open(normal_path).get()
            if mask.ndim == 3:
                mask = mask[..., 0]
            depth_ok = np.isfinite(depth).all(axis=-1) if depth.ndim == 3 else np.isfinite(depth)
            normal_ok = np.isfinite(normal).all(axis=-1) if normal.ndim == 3 else np.isfinite(normal)
            mat_ok = np.isfinite(material_raw).all(axis=-1)

            valid_alb = (mask > 0.5) & depth_ok & normal_ok
            valid_mat = (mask > 0.5) & mat_ok & ~(
                (material[:, :, 0] == 0.0) & (material[:, :, 1] == 0.0)
            )
            valid_alb = cv2.resize(
                valid_alb.astype(np.uint8), (new_W, new_H), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            valid_mat = cv2.resize(
                valid_mat.astype(np.uint8), (new_W, new_H), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            sample["mask_alb"] = torch.from_numpy(valid_alb)
            sample["mask_mat"] = torch.from_numpy(valid_mat)

        return sample


def compute_scale(pred, gt, eps=1e-3, mask=None):
    """Per-channel least-squares albedo scale, optionally restricted to a mask."""
    B, C, H, W = pred.shape
    pred = pred.reshape(B, C, -1)
    gt = gt.reshape(B, C, -1)
    if mask is not None:
        mask = mask.reshape(B, 1, -1).to(pred.dtype)
        pred = pred * mask
        gt = gt * mask
    denom = torch.sum(pred * pred, dim=-1)
    nume = torch.sum(pred * gt, dim=-1)
    return nume / (denom + eps)


def psnr_with_mask(pred, gt, mask):
    mse = (((pred - gt) ** 2) * mask).reshape(pred.shape[0], -1).sum(dim=1, keepdim=True)
    denom = mask.expand_as(pred).reshape(pred.shape[0], -1).sum(dim=1, keepdim=True)
    mse = mse / denom.clamp(min=1)
    return 20 * torch.log10(1.0 / torch.sqrt(mse.clamp(min=1e-12)))


def rmse_with_mask(pred, gt, mask):
    mse = (((pred - gt) ** 2) * mask).sum() / mask.sum().clamp(min=1)
    return torch.sqrt(mse.clamp(min=1e-12))


def load_checkpoint(ckpt: str, device: torch.device) -> MVInverse:
    if os.path.isfile(ckpt):
        model = MVInverse().to(device).eval()
        print(f"[model] loading local checkpoint: {ckpt}", flush=True)
        if ckpt.endswith(".safetensors"):
            weight = load_file(ckpt, device=str(device))
        else:
            try:
                weight = torch.load(ckpt, map_location=device, weights_only=True)
            except TypeError:
                # Older PyTorch versions do not have the weights_only argument.
                weight = torch.load(ckpt, map_location=device)
            except Exception:
                # Fallback for legacy checkpoints containing non-tensor metadata.
                weight = torch.load(ckpt, map_location=device, weights_only=False)
            if isinstance(weight, dict):
                if "model" in weight and isinstance(weight["model"], dict):
                    weight = weight["model"]
                elif "state_dict" in weight and isinstance(weight["state_dict"], dict):
                    weight = weight["state_dict"]

        missing, unexpected = model.load_state_dict(weight, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint/model mismatch for {ckpt}: "
                f"missing={len(missing)} {list(missing)[:5]} "
                f"unexpected={len(unexpected)} {list(unexpected)[:5]}"
            )
        model.eval()
        print("[model] checkpoint loaded successfully (all state_dict keys matched)", flush=True)
        return model

    looks_like_hf_repo = (
        not os.path.isabs(ckpt)
        and ckpt.count("/") == 1
        and not ckpt.startswith(".")
        and not ckpt.endswith((".pt", ".pth", ".safetensors", ".bin"))
    )
    if not looks_like_hf_repo:
        raise FileNotFoundError(f"Local checkpoint not found: {ckpt}")

    print(f"[model] loading checkpoint from Hugging Face Hub: {ckpt}", flush=True)
    model = MVInverse.from_pretrained(ckpt).to(device).eval()
    print("[model] Hugging Face checkpoint loaded successfully", flush=True)
    return model


def evaluate(args):
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[eval] device={device}", flush=True)

    dataset = MaterialEvaluationDataset(args.dataset, use_mask=args.use_mask)
    if args.limit is not None:
        dataset.pairs = dataset.pairs[: args.limit]
        print(f"[eval] limiting evaluation to first {len(dataset.pairs)} samples", flush=True)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    model = load_checkpoint(args.ckpt, device)
    lpips_fn = LPIPS("alex", "0.1").to(device).eval()
    checkpoint_name = Path(args.ckpt).stem if os.path.isfile(args.ckpt) else args.ckpt.strip("/").replace("/", "_")

    output_dir = Path(args.save_dir) if args.save_dir else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    ssims, psnrs, lpipss = [], [], []
    metallic_rmses, roughness_rmses = [], []
    metallic_rmses_srgb, roughness_rmses_srgb = [], []
    per_sample = []

    with torch.no_grad():
        for idx, data in enumerate(
            tqdm(dataloader, desc=f"Table 1 material eval ({checkpoint_name})")
        ):
            image = data["image"].to(device).unsqueeze(1)
            gt_albedo = data["albedo"].to(device)
            gt_metallic = data["metallic"].to(device)
            gt_roughness = data["roughness"].to(device)
            if args.use_mask:
                mask_alb = data["mask_alb"].to(device).unsqueeze(1).bool()
                mask_mat = data["mask_mat"].to(device).unsqueeze(1).bool()
                if mask_alb.sum() == 0 or mask_mat.sum() == 0:
                    raise RuntimeError(
                        f"Empty valid-region mask for sample {idx}: {dataset.pairs[idx][0]}"
                    )

            predictions = model(image)
            pred_albedo = predictions["albedo"].squeeze(1).permute(0, 3, 1, 2)
            pred_metallic = predictions["metallic"].squeeze(1).permute(0, 3, 1, 2)
            pred_roughness = predictions["roughness"].squeeze(1).permute(0, 3, 1, 2)

            # Least-squares scale for albedo, fitted on valid pixels.
            albedo_scale = compute_scale(
                pred_albedo, gt_albedo, mask=mask_alb if args.use_mask else None
            ).unsqueeze(-1).unsqueeze(-1)
            pred_albedo = (pred_albedo * albedo_scale).clamp(0, 1)

            # Invalid albedo pixels are filled with GT before image metrics.
            pred_albedo_vis = (
                torch.where(mask_alb, pred_albedo, gt_albedo)
                if args.use_mask
                else pred_albedo
            )
            ssim_val = ssim(pred_albedo_vis, gt_albedo)
            psnr_val = (
                psnr_with_mask(pred_albedo, gt_albedo, mask_alb)
                if args.use_mask
                else psnr(pred_albedo, gt_albedo)
            )
            lpips_val = lpips_fn(pred_albedo_vis, gt_albedo)

            if args.use_mask:
                metallic_rmse_val = rmse_with_mask(pred_metallic, gt_metallic, mask_mat)
                roughness_rmse_val = rmse_with_mask(pred_roughness, gt_roughness, mask_mat)
            else:
                metallic_rmse_val = rmse(pred_metallic, gt_metallic)
                roughness_rmse_val = rmse(pred_roughness, gt_roughness)

            pred_metallic_srgb = linear_to_srgb_tensor(pred_metallic)
            gt_metallic_srgb = linear_to_srgb_tensor(gt_metallic)
            pred_roughness_srgb = linear_to_srgb_tensor(pred_roughness)
            gt_roughness_srgb = linear_to_srgb_tensor(gt_roughness)
            if args.use_mask:
                metallic_rmse_srgb_val = rmse_with_mask(
                    pred_metallic_srgb, gt_metallic_srgb, mask_mat
                )
                roughness_rmse_srgb_val = rmse_with_mask(
                    pred_roughness_srgb, gt_roughness_srgb, mask_mat
                )
            else:
                metallic_rmse_srgb_val = rmse(pred_metallic_srgb, gt_metallic_srgb)
                roughness_rmse_srgb_val = rmse(pred_roughness_srgb, gt_roughness_srgb)

            ssims.append(ssim_val.detach().cpu())
            psnrs.append(psnr_val.detach().cpu())
            lpipss.append(lpips_val.detach().cpu())
            metallic_rmses.append(metallic_rmse_val.detach().cpu())
            roughness_rmses.append(roughness_rmse_val.detach().cpu())
            metallic_rmses_srgb.append(metallic_rmse_srgb_val.detach().cpu())
            roughness_rmses_srgb.append(roughness_rmse_srgb_val.detach().cpu())

            if args.dump_per_sample:
                row = {
                    "idx": idx,
                    "image": os.path.relpath(dataset.pairs[idx][0], args.dataset),
                    "SSIM": float(ssim_val.mean()),
                    "PSNR": float(psnr_val.mean()),
                    "LPIPS": float(lpips_val.mean()),
                    "Metallic_RMSE": float(metallic_rmse_val),
                    "Roughness_RMSE": float(roughness_rmse_val),
                    "Metallic_RMSE_sRGB": float(metallic_rmse_srgb_val),
                    "Roughness_RMSE_sRGB": float(roughness_rmse_srgb_val),
                    "Albedo_Scale": float(albedo_scale.mean()),
                }
                if args.use_mask:
                    row["Mask_Valid"] = float(mask_alb.float().mean())
                per_sample.append(row)

    mean_ssim = torch.tensor(ssims).mean().item()
    mean_psnr = torch.tensor(psnrs).mean().item()
    mean_lpips = torch.tensor(lpipss).mean().item()
    mean_metallic_rmse = torch.tensor(metallic_rmses).mean().item()
    mean_roughness_rmse = torch.tensor(roughness_rmses).mean().item()
    mean_metallic_rmse_srgb = torch.tensor(metallic_rmses_srgb).mean().item()
    mean_roughness_rmse_srgb = torch.tensor(roughness_rmses_srgb).mean().item()

    print("\n--- Evaluation Complete ---")
    print(f"  Model: {checkpoint_name}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Sample Num: {len(psnrs)}")
    print(f"  Protocol: {'masked valid regions (Table 1)' if args.use_mask else 'no mask (ablation)'}")
    print("-" * 27)
    print(f"  Avg SSIM : {mean_ssim:>12.7f}")
    print(f"  Avg PSNR : {mean_psnr:>12.7f}")
    print(f"  Avg LPIPS: {mean_lpips:>12.7f}")
    print(f"  Avg Metallic RMSE: {mean_metallic_rmse:>12.7f}")
    print(f"  Avg Roughness RMSE: {mean_roughness_rmse:>12.7f}")
    print(f"  Avg Metallic RMSE (sRGB): {mean_metallic_rmse_srgb:>12.7f}")
    print(f"  Avg Roughness RMSE (sRGB): {mean_roughness_rmse_srgb:>12.7f}")
    print("-" * 27)

    full_results = {
        "method": checkpoint_name,
        "SSIM": mean_ssim,
        "PSNR": mean_psnr,
        "LPIPS": mean_lpips,
        "Metallic_RMSE": mean_metallic_rmse,
        "Roughness_RMSE": mean_roughness_rmse,
        "Metallic_RMSE_sRGB": mean_metallic_rmse_srgb,
        "Roughness_RMSE_sRGB": mean_roughness_rmse_srgb,
        "num_samples": len(psnrs),
        "use_mask": bool(args.use_mask),
    }

    if output_dir is None:
        print("[save] --save_dir not provided, results not written to disk", flush=True)
        return

    results_path = output_dir / f"results_{checkpoint_name}.json"
    with open(results_path, "w") as fp:
        json.dump(full_results, fp, indent=True)
    print(f"[save] average results -> {results_path}", flush=True)

    if args.dump_per_sample:
        csv_path = output_dir / f"per_sample_{checkpoint_name}.csv"
        with open(csv_path, "w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(per_sample[0].keys()))
            writer.writeheader()
            writer.writerows(per_sample)
        print(f"[save] per-sample results -> {csv_path}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(
        description=(
            "Reproduce MVInverse Table 1 material metrics on the InteriorVerse test set."
        )
    )
    parser.add_argument(
        "--dataset",
        default="datasets/interiorverse",
        type=str,
        help="Root directory of the InteriorVerse test split (contains test.txt and data/).",
    )
    parser.add_argument(
        "--ckpt",
        default="maddog241/mvinverse",
        type=str,
        help="Local checkpoint path (.pt, .pth, .safetensors) or Hugging Face Hub repo ID (default: maddog241/mvinverse).",
    )
    parser.add_argument(
        "--save_dir",
        default=None,
        type=str,
        help="Directory for results_<name>.json and optional per-sample CSV.",
    )
    parser.add_argument(
        "--limit",
        default=None,
        type=int,
        help="Only evaluate the first N samples (default: evaluate all).",
    )
    parser.add_argument(
        "--dump_per_sample",
        action="store_true",
        help="Write per-sample metrics to CSV next to the JSON result.",
    )
    parser.add_argument(
        "--use_mask",
        dest="use_mask",
        action="store_true",
        default=True,
        help="Evaluate on valid InteriorVerse regions (default: on; Table 1 protocol).",
    )
    parser.add_argument(
        "--no_mask",
        dest="use_mask",
        action="store_false",
        help="Disable valid-region masks (ablation only; not Table 1 protocol).",
    )
    parser.add_argument(
        "--device",
        default=None,
        type=str,
        help="Device to use, e.g. cuda or cpu (default: cuda if available, else cpu).",
    )
    args = parser.parse_args()
    evaluate(args)
