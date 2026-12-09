<div align="center">

# Luminance Constancy in Intrinsic Image Decomposition<br>via Cross-Illumination Albedo Invariance (CIAI)

**Train on two photos of one scene under different light, and the estimated surface brightness changes much less.**

**Khang Tran** &middot; MSc thesis project with 3DUniversum, University of Amsterdam, Jan to Jul 2026 &middot; defended at NTNU, Sep 2026

[![Report](https://img.shields.io/badge/Report-PDF-b31b1b.svg)](documents/thesis/Main.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-A34730.svg)](https://tmkhang1999.github.io/CIAI/)
[![Portfolio](https://img.shields.io/badge/Portfolio-tmkhang1999.github.io-181717.svg)](https://tmkhang1999.github.io)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-EE4C2C.svg)](https://pytorch.org)

<img src="documents/thesis/images/readme/ciai-hero.jpg" width="100%" alt="One held-out scene under three flash directions. Columns: input, ground-truth albedo, our albedo, CRefNet, Marigold-Light and RGB-X."/>

</div>

**Figure 1.** One held-out scene under three flash directions. The surfaces do not change, so the albedo should not either. CRefNet and Marigold-Light shift in brightness as the light changes, and RGB-X, whose brightness is about as steady as ours on this scene, turns the blue jacket grey at light 18. Ours changes less. All seven methods are compared in Figure 5.

## Overview

- **Problem.** A single photograph cannot tell a dark surface from a dimly lit one, so part of the lighting leaks into the recovered albedo (the surface's own reflectance). The same wall can come out lighter or darker depending on how the room was lit. This work started from enhancing interior photographs, for example for real-estate listings, at 3DUniversum. Brightening only the shading keeps the materials as they are, but only if the albedo holds no lighting (Figure 2).
- **Goal.** Predict, from one image, an albedo whose luminance stays steady when only the light changes.
- **Why it is hard.** Real photographs have no albedo ground truth. Stability alone has a trivial solution. A flat grey albedo never changes, but it is wrong (Figure 3). And the only real dataset with many lights per scene and a dense albedo reference, MID, uses a white flash, so its light colour barely changes.
- **Idea.** Two photographs of one scene under different lighting go through the same network. Their albedos must agree, and their shadings must explain the change in brightness. The pairs are used only in training, so inference is one image and one pass.
- **Result.** In a matched ablation of the final model, CIAI cuts the luminance variation of a material across lighting by **39%**. It also lowers the dense albedo error (LMSE) on raw ARAP renderings by **7%**, a benchmark never used in training.
- **Cost.** The model has 18.5M trainable parameters, about 70x fewer than the diffusion baselines (about 1290M), and takes 0.148 s per image against 0.8 to 1.0 s for them (about 5x faster).

<div align="center">
<img src="documents/thesis/images/readme/ciai-enhance.jpg" width="100%" alt="An indoor photograph, the same photograph brightened as a whole, and brightened through the predicted shading only, with 2x crops of the lamp and its shadow."/>
</div>

**Figure 2.** Why a clean albedo matters. Brightening the whole image (middle) also lifts dark materials, so the dark lamp turns grey. Brightening only our predicted shading (right) lightens the shadow on the wall and keeps the lamp dark.

<div align="center">
<img src="documents/thesis/images/readme/ciai-stable-vs-correct.jpg" width="85%" alt="Schematic: three materials predicted from two frames. (a) The brightness pattern of the light stays in the albedo. (b) A flat grey albedo is identical in both frames but has lost all colour. (c) The goal is identical and keeps the colours."/>
</div>

**Figure 3.** Why stability must be read next to accuracy. A flat grey albedo (b) is perfectly stable, so CIAI has a second loss, and every stability score here is reported next to an accuracy score.

## Contributions

1. **A paired training strategy on real photographs.** Pairs from MID, with pseudo-ground-truth albedo, are used in a second training stage on top of supervised training.
2. **A matched ablation** that isolates the effect of CIAI on luminance stability and on albedo accuracy, and a comparison with six other methods.
3. **Few trainable parameters.** Only 18.5M parameters are trained, on top of a frozen DINOv2-L encoder, and inference needs one image and one pass.
4. **An evaluation that reports every stability score next to an accuracy score**, so a flat grey albedo cannot look good.

## Method

<div align="center">
<img src="documents/thesis/images/readme/ciai-mechanism-anim.svg" width="90%" alt="Two photographs of one scene pass through a shared model; the two albedos are tied by L_inv and the two shadings by L_expl."/>
</div>

**Figure 4.** CIAI in training. Two photographs of one scene, taken with the flash in two directions, go through one shared model. `L_inv` ties the two albedos and `L_expl` ties the two shadings. The pairs are used only in training; at test time the model takes one image.

The model is a frozen DINOv2-L encoder with a DPT decoder, an albedo head and a three-channel shading head (18.5M trainable parameters). A residual R = (I - A * S)<sub>+</sub> absorbs highlights. Training has two stages:

- **Stage A.** Supervised training on Hypersim and InteriorVerse, so the albedo has a reference colour before any pair is used.
- **Stage B (CIAI).** Training continues on pairs from the Multi-Illumination Dataset (MID), where every scene is photographed 25 times with a flash bounced in a different direction, with the pseudo-ground-truth albedo from [MIDIntrinsics](https://github.com/compphoto/MIDIntrinsics). The first frame of a pair is white-balanced and supervised; the second is left raw, so it keeps its own light colour. Two losses tie the pair:
  - `L_inv`: masked L1 between the two albedos.
  - `L_expl`: the log luminance ratio of the two shadings must equal that of the two images, which rules out a flat albedo.

The model also has a **colour path** (an RGB skip into the albedo head and a chroma loss), which keeps the albedo colour that the frozen encoder tends to wash out. It is a design choice of the model, not part of CIAI.

## Results

All MID numbers use the 30 held-out scenes with raw input. The ablation starts from one shared checkpoint with the same data and steps. The figures show the same model trained for 20k further iterations.

| CIAI | Colour path | C<sub>mat</sub> &darr; | Cast<sub>rel</sub> &darr; | MAW &Delta;E &darr; | ARAP raw LMSE &darr; |
|:---:|:---:|:---:|:---:|:---:|:---:|
| off | off | 0.250 | 0.477 | 4.43 | 0.0463 |
| on  | off | 0.180 | 0.447 | 4.63 | 0.0397 |
| off | on  | 0.259 | 0.444 | **4.12** | 0.0426 |
| on  | on  | **0.157** | **0.425** | 4.16 | **0.0396** |

**Table 1.** Matched ablation. C<sub>mat</sub> is the luminance variation of a material across lighting, Cast<sub>rel</sub> the relative hue drift. The last row is our model.

| Method | C<sub>mat</sub> &darr; | Cast<sub>rel</sub> &darr; | Chroma err &darr; | MAW &Delta;E &darr; |
|:---|:---:|:---:|:---:|:---:|
| **Ours** | 0.157 | 0.425 | 0.129 | 4.16 |
| CD-IID | 0.190 | **0.306** | **0.090** | **3.37**\* |
| RGB&rarr;X | **0.128** | 0.338 | 0.203 | - |
| CRefNet | 0.151 | 0.355 | 0.201 | 3.97 |
| Marigold-App | 0.193 | 0.355 | 0.195 | 3.78 |
| Marigold-Light | 0.546 | 0.392 | 0.154 | 4.21 |
| Ordinal Shading | 0.252 | 0.549 | 0.148 | 6.88 |

**Table 2.** Comparison with other methods. \* Value reported in the CD-IID paper.

<div align="center">
<img src="documents/thesis/images/readme/ciai-qualitative.jpg" width="100%" alt="Grid comparing input, pseudo-ground-truth albedo and predictions from seven methods across three flash directions of one scene, with two regions tracked by coloured boxes."/>
</div>

**Figure 5.** One held-out scene, three flash directions, seven methods. The red and blue boxes track the same two regions in every panel, so any change between rows comes from the model.

1. **CIAI improves luminance stability.** C<sub>mat</sub> drops by 28% and 39% in the two matched pairs. Our model is more stable than CD-IID, both Marigold variants and Ordinal Shading, level with CRefNet, and behind RGB&rarr;X.
2. **CIAI improves accuracy where the input carries its lighting.** On raw ARAP, albedo LMSE drops by 14% and 7%.

## Limitations

- **CIAI constrains luminance, not colour.** `L_expl` sees brightness only, and the MID flash is white, so the pairs change mainly the direction and intensity of the light. Colour shifts of the light are left to the future work below.
- **It is not the best on every score.** RGB&rarr;X is more luminance-stable (C<sub>mat</sub> 0.128 against 0.157), and CD-IID has a lower hue drift, chroma error and MAW error (Table 2).

## Future work

Next, we will test CIAI on other architectures and on scenes lit by coloured light.

<div align="center">
<img src="documents/thesis/images/readme/ciai-pipeline.jpg" width="100%" alt="Future pipeline: two photographs of one view under different light colours go through a shared model with three outputs (albedo, grey shading, shading chroma), tied by three losses."/>
</div>

**Figure 6.** Future pipeline. The output panels are ground-truth targets from a rendered 3D-Front scene (S = I / A), not predictions.

1. **Cross-architecture test.** We will train a CNN, a fine-tuned ViT and a single-step diffusion model with and without CIAI, with the same data and three seeds.
2. **Model.** We will split the shading into a grey part and a chroma part, I = A * (S<sub>lum</sub> * C) + R (`src/models/trifactor_net.py`).
3. **Loss.** We will add a chroma explanation loss on C for pairs whose light colour changes (`src/losses/trifactor_loss.py`).
4. **Data.** We will train on rendered coloured-light pairs from 3D-FRONT with exact albedo (`scripts/render_3dfront_dataset_v2.py`, needs Blender 4.2), and on real coloured-light pairs such as LSMI.

## Quick start

```bash
git clone https://github.com/tmkhang1999/CIAI.git && cd CIAI
conda create -n ciai python=3.10 -y && conda activate ciai
pip install -r requirements.txt
python tests/smoke_test.py          # one training step per config on random data, CPU, about 1 min
```

After training (below), decompose a photograph with your Stage B checkpoint:

```bash
python tests/infer/infer_wild.py --image your_photo.jpg \
    --checkpoint checkpoints/ciai/checkpoint_iter_40000.pth --device cuda --max_size 1280   # or mps / cpu
```

## Training

Place the datasets next to this repository: `datasets/hypersim/`, `datasets/MIDIntrinsics/{train,test}/` and `datasets/IndoorInverseRendering/interiorverse/` ([Hypersim](https://github.com/apple/ml-hypersim), [MIDIntrinsics](https://github.com/compphoto/MIDIntrinsics), [InteriorVerse](https://interiorverse.github.io/)).

```bash
bash scripts/train.sh --config stage_a --cuda 0                  # Stage A, stop at 19k
bash scripts/train.sh --config ciai --cuda 0 --skip-optimizer   # Stage B (CIAI) from the 19k checkpoint
```

`ablation_none`, `ablation_ciai`, `ablation_colour` and `ciai` are the four ablation rows, and `ciai` is the reported model. All runs used one 24 GB GPU; a CIAI step runs two forward passes. The CIAI losses are in `src/losses/ciai.py` and take plain tensors, so any model that outputs an albedo and a shading can use them.

## Evaluation

```bash
CKPT=checkpoints/ciai/checkpoint_iter_40000.pth   # your Stage B checkpoint
python tests/eval/eval_mid_constancy.py --ckpts $CKPT --mid-root ../datasets/MIDIntrinsics --split test --save-json
python tests/eval/eval_maw.py --ckpts $CKPT --save-json
python tests/eval/eval_arap.py --checkpoint $CKPT --constancy
```

## Related work

CIAI follows Siamese representation learning and multi-view consistency: two views of one thing should share one property. Paired-illumination training for IID was proposed before, from time-lapse sequences (BigTime, Li and Snavely, 2018) and multi-illumination pairs (Lettry et al., 2018; Ma et al., 2018; Kinoshita and Kiya, 2022). CIAI differs in that it is a second training stage on top of supervised synthetic training in a modern feed-forward model, on raw real photographs with a pseudo-ground-truth albedo. CD-IID (Careaga and Aksoy, 2024) predicts the shading colour in a separate stage, which is the direction of our future work.

## Citation

```bibtex
@misc{tran2026ciai,
  title  = {Luminance Constancy in Intrinsic Image Decomposition via
            Cross-Illumination Albedo Invariance ({CIAI})},
  author = {Tran, Khang},
  year   = {2026},
  note   = {Project report based on the author's MSc thesis (Erasmus Mundus
            Joint Master in Computational Colour and Spectral Imaging, NTNU)},
  url    = {https://github.com/tmkhang1999/CIAI}
}
```

## Acknowledgements

This work started as an MSc thesis supervised by Prof. Luis Gomez Robledo and Prof. Seyed Ali Amirshahi (COSI),
with Dr. Sezer Karaoglu and Prof. Theo Gevers at the host institution. It builds on
[DINOv2](https://github.com/facebookresearch/dinov2) and [DPT](https://github.com/isl-org/DPT), and uses
[MID](https://projects.csail.mit.edu/illumination/), [MIDIntrinsics](https://github.com/compphoto/MIDIntrinsics),
[Hypersim](https://github.com/apple/ml-hypersim), [InteriorVerse](https://interiorverse.github.io/),
[MAW](https://measuredalbedo.github.io/), [IIW](http://opensurfaces.cs.cornell.edu/intrinsic/) and ARAP.
Baselines: [Marigold-IID](https://github.com/prs-eth/Marigold),
[Ordinal Shading and CD-IID](https://github.com/compphoto/Intrinsic), RGB&rarr;X and CRefNet.
