# CLIP & SigLIP 3D Architecture Explorer — arXiv:2103.00020 & arXiv:2303.15343

An interactive 3D web application explaining **CLIP** (*"Learning Transferable Visual Models From Natural Language Supervision"*, [arXiv:2103.00020](https://arxiv.org/pdf/2103.00020)) and **SigLIP** (*"Sigmoid Loss for Language Image Pre-Training"*, [arXiv:2303.15343](https://arxiv.org/pdf/2303.15343)).

## Features
- **Interactive 3D Dual-Encoder Contrastive Pipeline (`engine3d.js`)**:
  - 360° orbit camera, zoom, camera presets (*Isometric*, *Vision Tower*, *Text Tower*, *N×N Matrix*, *Top-Down*), and auto-orbit.
  - Step-by-step animated walkthrough across all 6 stages:
    0. Image–Text Pair Batch ($N$ pairs)
    1. Parallel Vision Tower $f_{\text{img}}(I)$ & Text Tower $f_{\text{txt}}(T)$
    2. Multimodal Projection & L2 Normalization ($\mathbf{u}_i, \mathbf{v}_j$)
    3. Interactive $N \times N$ Pairwise Cosine Similarity Matrix
    4. Loss Objective Mode Switch: **CLIP Global Softmax All-Gather** vs. **SigLIP Chunked Pairwise Sigmoid**
    5. Zero-Shot Transfer via Natural Language Prompts
  - Click any 3D image, caption, or similarity bar to inspect its alignment and loss.
- **Live Loss & Zero-Shot Simulator (`dataset.js`)**:
  - 6 built-in procedural image–text pairs plus **Custom Text Input & Pair Generator** (generate a matching procedural 3D pair from any text, update an active Text Tower caption $T_j$ to test mismatches, or add custom zero-shot prompts) and **Custom Image Upload**.
  - Tokenized Text Tower preview (`[SOS] ... [EOS]`), interactive temperature ($t$) and negative-prior bias ($b$) sliders, and a live $\sigma(t \cdot \cos + b)$ response curve.
- **CLIP vs. SigLIP Comparison Lab, Benchmarks & Quiz**:
  - Interactive batch size ($512$ to $1\text{M}$) & chip count ($D$) scaling comparison.
  - Paper equations, ImageNet zero-shot benchmark tables (CLIP `76.2%` ViT-L/14@336px, SigLIP So400m `83.1%`, SigLiT `84.5%`), and a 5-question interactive quiz.

## Run Locally
```bash
cd /home/sivamohanbabu/clip-siglip-3d-explorer
python3 -m http.server 8080
```
Open `http://localhost:8080/index.html` in your browser.
