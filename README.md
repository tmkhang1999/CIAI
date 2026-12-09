<div align="center">

# Luminance Constancy in Intrinsic Image Decomposition<br>via Cross-Illumination Albedo Invariance (CIAI)

From one photograph, predict each surface's own colour (its albedo) so that it stays the same when only the light changes.

**Khang Tran** &middot; MSc thesis project with 3DUniversum, University of Amsterdam, Jan to Jul 2026 &middot; defended at NTNU, Sep 2026

[![Report](https://img.shields.io/badge/Report-PDF-A34730.svg)](documents/thesis/Main.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-A34730.svg)](https://tmkhang1999.github.io/CIAI/)
[![Portfolio](https://img.shields.io/badge/Portfolio-tmkhang1999.github.io-292724.svg)](https://tmkhang1999.github.io)
[![Python](https://img.shields.io/badge/Python-3.10+-292724.svg)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-292724.svg)](https://pytorch.org)

<img src="documents/thesis/images/readme/ciai-hero.jpg" width="100%" alt="One held-out scene under three flash directions. Columns: input, ground-truth albedo, our albedo, CRefNet, Marigold-Light and RGB-X."/>

</div>

**Figure 1.** One scene, three flash directions. The surfaces do not change, so their albedo should not either. CRefNet and Marigold-Light get brighter or darker with the light, and RGB-X turns the blue jacket grey at light 18. Ours changes less.

## In short

| | |
|:--|:--|
| **Problem** | A single photo cannot tell a dark wall from a dimly lit one, so part of the light ends up in the predicted albedo. |
| **Goal** | An albedo whose luminance stays steady when only the light changes, from one image and one pass. |
| **Idea** | In training, show the model two photos of the same scene under different light. Their albedos must agree, and their shadings must explain the change. |
| **Result** | **-39%** luminance variation of a material across lighting, **-7%** albedo error on an unseen benchmark, with **18.5M** trained parameters (about 70x fewer and 5x faster than diffusion models). |

**Why it matters.** This work started at 3DUniversum with enhancing interior photographs, for example for real-estate listings. If the albedo holds no light, you can brighten only the shading and the materials keep their real colour (Figure 2).

<div align="center">
<img src="documents/thesis/images/readme/ciai-enhance.jpg" width="100%" alt="An indoor photograph, the same photograph brightened as a whole, and brightened through the predicted shading only, with 2x crops of the lamp and its shadow."/>
</div>

**Figure 2.** Brightening the whole image (middle) also lifts the dark lamp to grey. Brightening only our predicted shading (right) lightens the shadow and keeps the lamp dark.

## How it works

<div align="center">
<img src="documents/thesis/images/readme/ciai-mechanism-anim.svg" width="90%" alt="Two photographs of one scene pass through a shared model; the two albedos are tied by L_inv and the two shadings by L_expl."/>
</div>

**Figure 3.** CIAI in training. Two photographs of one scene, taken with the flash in two directions, go through one shared model. `L_inv` ties the two albedos and `L_expl` ties the two shadings. At test time the model takes one image.

1. **Stage A.** Supervised training on the synthetic Hypersim and InteriorVerse datasets, so the albedo has a reference colour first.
2. **Stage B (CIAI).** Training continues on photo pairs from the Multi-Illumination Dataset (MID), with the pseudo-ground-truth albedo from [MIDIntrinsics](https://github.com/compphoto/MIDIntrinsics). Two losses tie each pair:
   - `L_inv`: the two albedos must be equal (masked L1).
   - `L_expl`: the luminance ratio of the two shadings must equal that of the two images. A flat grey albedo would be perfectly stable but wrong, and this loss rules it out.

<details>
<summary><b>Model details</b></summary>

A frozen DINOv2-L encoder, a DPT decoder, an albedo head and a three-channel shading head, 18.5M trainable parameters and 0.148 s per image. A residual R = (I - A * S)<sub>+</sub> absorbs highlights. The first frame of each pair is white-balanced and supervised; the second stays raw, so it keeps its own light colour. A **colour path** (an RGB skip into the albedo head and a chroma loss) keeps the colour that the frozen encoder tends to wash out. It is part of the model, not of CIAI.

</details>

## Results

| CIAI | Colour path | C<sub>mat</sub> &darr; | Cast<sub>rel</sub> &darr; | MAW &Delta;E &darr; | ARAP raw LMSE &darr; |
|:---:|:---:|:---:|:---:|:---:|:---:|
| off | off | 0.250 | 0.477 | 4.43 | 0.0463 |
| on  | off | 0.180 | 0.447 | 4.63 | 0.0397 |
| off | on  | 0.259 | 0.444 | **4.12** | 0.0426 |
| on  | on  | **0.157** | **0.425** | 4.16 | **0.0396** |

**Table 1.** Matched ablation: every row starts from one shared checkpoint with the same data and steps. C<sub>mat</sub> is the luminance variation of a material across lighting, Cast<sub>rel</sub> the relative hue drift. The last row is our model. MID numbers use the 30 held-out scenes with raw input.

- **CIAI makes luminance steadier.** C<sub>mat</sub> drops by 28% and 39% in the two matched pairs.
- **CIAI also makes the albedo more accurate where the input keeps its lighting.** On raw ARAP renderings, never used in training, LMSE drops by 14% and 7%.

<div align="center">
<img src="documents/thesis/images/readme/ciai-qualitative.jpg" width="100%" alt="Grid comparing input, pseudo-ground-truth albedo and predictions from seven methods across three flash directions of one scene, with two regions tracked by coloured boxes."/>
</div>

**Figure 4.** One held-out scene, three flash directions, seven methods. The red and blue boxes track the same two regions in every panel. The figures show the same model trained for 20k further iterations.

<details>
<summary><b>Comparison with six other methods</b></summary>

| Method | C<sub>mat</sub> &darr; | Cast<sub>rel</sub> &darr; | Chroma err &darr; | MAW &Delta;E &darr; |
|:---|:---:|:---:|:---:|:---:|
| **Ours** | 0.157 | 0.425 | 0.129 | 4.16 |
| CD-IID | 0.190 | **0.306** | **0.090** | **3.37**\* |
| RGB&rarr;X | **0.128** | 0.338 | 0.203 | - |
| CRefNet | 0.151 | 0.355 | 0.201 | 3.97 |
| Marigold-App | 0.193 | 0.355 | 0.195 | 3.78 |
| Marigold-Light | 0.546 | 0.392 | 0.154 | 4.21 |
| Ordinal Shading | 0.252 | 0.549 | 0.148 | 6.88 |

**Table 2.** \* Value reported in the CD-IID paper. Our model is more luminance-stable than CD-IID, both Marigold variants and Ordinal Shading, level with CRefNet, and behind RGB&rarr;X.

</details>

## Limitations

- **CIAI constrains luminance, not colour.** `L_expl` sees brightness only, and the MID flash is white, so the pairs change mainly the direction and intensity of the light.
- **It is not the best on every score.** RGB&rarr;X is more luminance-stable (C<sub>mat</sub> 0.128 against 0.157), and CD-IID has a lower hue drift, chroma error and MAW error (Table 2).

## Next: from luminance to colour

The next model splits the shading into a grey part and a colour part, I = A * (S<sub>lum</sub> * C) + R, so a change in light colour has somewhere to go other than the albedo. We will also test CIAI on a CNN, a fine-tuned ViT and a single-step diffusion model, with the same data and three seeds.

<details>
<summary><b>Planned pipeline and code</b></summary>

<div align="center">
<img src="documents/thesis/images/readme/ciai-pipeline.jpg" width="100%" alt="Future pipeline: two photographs of one view under different light colours go through a shared model with three outputs (albedo, grey shading, shading chroma), tied by three losses."/>
</div>

**Figure 5.** Planned pipeline. The output panels are ground-truth targets from a rendered 3D-Front scene (S = I / A), not predictions.

- **Model:** `src/models/trifactor_net.py`.
- **Loss:** a chroma explanation loss on C for pairs whose light colour changes, in `src/losses/trifactor_loss.py`.
- **Data:** rendered coloured-light pairs from 3D-FRONT with exact albedo (`scripts/render_3dfront_dataset_v2.py`, needs Blender 4.2), and real coloured-light pairs such as LSMI.

</details>

## Use it

```bash
git clone https://github.com/tmkhang1999/CIAI.git && cd CIAI
conda create -n ciai python=3.10 -y && conda activate ciai
pip install -r requirements.txt
python tests/smoke_test.py          # one training step per config on random data, CPU, about 1 min
```

Decompose a photograph with a Stage B checkpoint:

```bash
python tests/infer/infer_wild.py --image your_photo.jpg \
    --checkpoint checkpoints/ciai/checkpoint_iter_40000.pth --device cuda --max_size 1280   # or mps / cpu
```

<details>
<summary><b>Training</b></summary>

Place the datasets next to this repository: `datasets/hypersim/`, `datasets/MIDIntrinsics/{train,test}/` and `datasets/IndoorInverseRendering/interiorverse/` ([Hypersim](https://github.com/apple/ml-hypersim), [MIDIntrinsics](https://github.com/compphoto/MIDIntrinsics), [InteriorVerse](https://interiorverse.github.io/)).

```bash
bash scripts/train.sh --config stage_a --cuda 0                  # Stage A, stop at 19k
bash scripts/train.sh --config ciai --cuda 0 --skip-optimizer   # Stage B (CIAI) from the 19k checkpoint
```

`ablation_none`, `ablation_ciai`, `ablation_colour` and `ciai` are the four ablation rows, and `ciai` is the reported model. All runs used one 24 GB GPU; a CIAI step runs two forward passes. The CIAI losses are in `src/losses/ciai.py` and take plain tensors, so any model that outputs an albedo and a shading can use them.

</details>

<details>
<summary><b>Evaluation</b></summary>

```bash
CKPT=checkpoints/ciai/checkpoint_iter_40000.pth   # your Stage B checkpoint
python tests/eval/eval_mid_constancy.py --ckpts $CKPT --mid-root ../datasets/MIDIntrinsics --split test --save-json
python tests/eval/eval_maw.py --ckpts $CKPT --save-json
python tests/eval/eval_arap.py --checkpoint $CKPT --constancy
```

</details>

<details>
<summary><b>Related work</b></summary>

CIAI follows Siamese representation learning and multi-view consistency: two views of one thing should share one property. Paired-illumination training for IID was proposed before, from time-lapse sequences (BigTime, Li and Snavely, 2018) and multi-illumination pairs (Lettry et al., 2018; Ma et al., 2018; Kinoshita and Kiya, 2022). CIAI differs in that it is a second training stage on top of supervised synthetic training in a modern feed-forward model, on raw real photographs with a pseudo-ground-truth albedo. CD-IID (Careaga and Aksoy, 2024) predicts the shading colour in a separate stage, which is the direction of our future work.

</details>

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
