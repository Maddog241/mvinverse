<h1 align="center">MVInverse: Feed-forward Multi-view Inverse Rendering in Seconds</h1>

<p align="center">
    <a href="https://arxiv.org/abs/2512.21003" target="_blank"><img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg" alt="arXiv"></a>
    <a href="https://maddog241.github.io/mvinverse-page/" target="_blank"><img src="https://img.shields.io/badge/Project-Page-orange" alt="Project Page"></a>
    <a href="https://huggingface.co/spaces/maddog241/mvinverse-demo" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow" alt="HF Demo"></a>
    <a href="https://huggingface.co/maddog241/mvinverse" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue" alt="HF Model"></a>
</p>

<div align="center">
    <a href="https://maddog241.github.io/mvinverse-page/">
        <img src="assets/framework.png" width="90%">
    </a>
    <p>
        <i>MVInverse enables feed-forward, multi-view consistent inverse rendering without per-scene optimization</i>
    </p>
</div>


## 🔔 Updates
* **[April 1, 2026]** ✨ Training code release, please see [Training Guide](training/README.md).
* **[December 24, 2025]** 🚀 Inference code release.


## 🌟 Overview
We introduce MVInverse, aiming to address the limitations of existing methods—such as inconsistent results or high computational costs—when reconstructing scene geometry and materials from multiple images. It introduces a feed-forward framework that leverages alternating attention mechanisms to directly and coherently predict holistic scene properties from an image sequence, achieving state-of-the-art performance in multi-view consistency, material and normal estimation quality.

## Usage

### 1. Clone & Install Dependencies
First, clone the repository and install the required packages.
```bash
git clone https://github.com/Maddog241/mvinverse.git
cd mvinverse
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install opencv-python huggingface_hub==0.35.0
```

### 2\. Run Inference from Command Line
You can run inference directly using the provided script. It processes a directory of images and generates corresponding material and geometry maps for each input frame.

#### Run on the example data (replace with the actual path to your model checkpoint)

`python inference.py --data_path examples/Courtroom  --save_path <your/output/dir>`

#### Run on your own data
`python inference.py --data_path <path/to/your/images_dir> --save_path <your/output/dir>`

Arguments:

  * `data_path`: Path to the input image directory. 
  * `ckpt`: Path to the model checkpoint file.
  * `save_path`: Directory where the output images will be saved. 
  * `num_frames`: Number of frames to process. Set to -1 to process all images in the directory. 
  * `device`: Device to run inference on (cuda or cpu). 

## Material Evaluation (Table 1)

`eval.py` reproduces the material metrics reported in Table 1 of MVInverse on the InteriorVerse test split. Install the additional evaluation dependencies with `pip install pyexr safetensors tqdm` (also listed in `requirements.txt`; note that `pyexr` requires system OpenEXR libraries, e.g. `libopenexr-dev` on Ubuntu/Debian).

### Dataset layout

Download the InteriorVerse test split and organize it as follows:

```
datasets/interiorverse/
├── test.txt
└── data/<scene_id>/
    ├── <frame>_im.exr
    ├── <frame>_albedo.exr
    ├── <frame>_material.exr   # R: roughness, G: metallic
    ├── <frame>_mask.exr
    ├── <frame>_depth.exr
    └── <frame>_normal.exr
```

`test.txt` contains one scene id per line.

### Run

By default, `eval.py` automatically downloads the released checkpoint from Hugging Face (`maddog241/mvinverse`):

```bash
python eval.py --dataset datasets/interiorverse --save_dir results/material_eval
```

To evaluate a local checkpoint file instead:

```bash
python eval.py \
    --ckpt <path/to/mvinverse_checkpoint.pt> \
    --dataset datasets/interiorverse \
    --save_dir results/material_eval \
    --dump_per_sample
```

Arguments:

- `--dataset`: root directory containing `test.txt` and `data/`.
- `--ckpt`: Hugging Face Hub repo ID (default: `maddog241/mvinverse`) or a local MVInverse checkpoint (`.pt`, `.pth`, or `.safetensors`); local checkpoints are strictly key-checked on load.
- `--save_dir`: directory for `results_<checkpoint_name>.json` and optional per-sample CSV.
- `--limit`: optional number of samples for a quick check.
- `--dump_per_sample`: also save per-sample metrics, albedo scale, and valid mask ratio.
- `--use_mask`: Table 1 protocol, enabled by default. `--no_mask` is for ablation only.
- `--device`: optional `cuda` or `cpu` device selection.

Evaluation protocol:

- InteriorVerse valid-region masks are used by default: albedo metrics use `mask > 0.5` together with finite depth and normal; material metrics use `mask > 0.5` with finite material and non-degenerate roughness/metallic values.
- Albedo is multiplied by a per-channel least-squares scale fitted on valid pixels and clamped to `[0, 1]`.
- Invalid albedo pixels are replaced with ground truth before SSIM and LPIPS; PSNR is computed on valid pixels.
- Metallic and roughness RMSE are computed on valid material pixels in linear space; sRGB diagnostics are also reported.
- LPIPS uses AlexNet (`alex`, v0.1); its pretrained weights and the AlexNet backbone weights are downloaded on first run if not cached.

The primary Table 1 metrics are `SSIM`, `PSNR`, `LPIPS`, `Metallic_RMSE`, and `Roughness_RMSE` in `results_<checkpoint_name>.json`. The `*_sRGB` fields are auxiliary diagnostics.

## Training 

Please see [Training Guide](training/README.md)

## 🙏 Acknowledgements

Our work is built upon these fantastic open-source projects:

  * [Pi3](https://github.com/yyfz/Pi3)
  * [VGGT](https://github.com/facebookresearch/vggt)
  * [Intrinsic Image Decomposition](https://github.com/compphoto/Intrinsic)


<!-- ## 📜 Citation

If you find our work useful, please consider citing:

```bibtex

``` -->
