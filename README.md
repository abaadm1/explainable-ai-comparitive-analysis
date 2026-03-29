# Explainable AI: Comparative Analysis of XAI Methods

PyTorch project that implements and compares three major explainable AI techniques for deep neural networks: Network Dissection for neuron interpretability, Grad-CAM variants for gradient-based explanations, and LIME for model-agnostic local explanations. The pipeline covers comprehensive analysis of ResNet architectures, quantitative comparison using Intersection over Union, and optimization of explanation quality.

## Results

Achieved **33.1% IoU** between LIME and Grad-CAM explanations on ImageNet samples. Network Dissection revealed **28.99% Jaccard similarity** between concepts learned by ImageNet vs Places365 models, with deeper layers showing significantly more abstract concept representations (279-313 unique concepts vs 65-68 in early layers). Processing times ranged from ~3 seconds (LIME) to ~4 minutes (ScoreCAM) per image.

## What this repo contains

| File | Purpose |
|------|--------|
| [`network_dissection.ipynb`](network_dissection.ipynb) | Analyze ResNet-18 models using CLIP-dissect, map neurons to concepts, compare ImageNet vs Places365. |
| [`grad_cam_analysis.ipynb`](grad_cam_analysis.ipynb) | Implement Grad-CAM, AblationCAM, ScoreCAM on ResNet-50, generate heatmaps for ImageNet samples. |
| [`lime_explanations.ipynb`](lime_explanations.ipynb) | Run optimized LIME pipeline, compute IoU vs Grad-CAM, save tuned parameters. |
| [`final_lime_params.pkl`](final_lime_params.pkl) | Optimized LIME parameters achieving best IoU performance. |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies. |

## Method

### Network Dissection
1. **Models**: ResNet-18 pretrained on ImageNet and Places365
2. **Concept Mapping**: CLIP-dissect framework with Broden dataset
3. **Analysis**: Layer-wise concept statistics, Jaccard similarity, visualization
4. **Output**: Neuron-concept mappings, concept diversity metrics

### Grad-CAM Variants
1. **Backbone**: ResNet-50 with ImageNet weights
2. **Methods**: Grad-CAM, AblationCAM, ScoreCAM on layer4[-1]
3. **Dataset**: 10 diverse ImageNet samples
4. **Evaluation**: Visual quality, processing time, localization accuracy

### LIME Explanations
1. **Segmentation**: Quickshift (kernel_size=4, max_dist=150, ratio=0.3)
2. **Optimization**: 600 samples, 12 features, Ridge regression (alpha=0.5)
3. **Metrics**: IoU vs Grad-CAM masks, processing time
4. **Parameters**: Tuned for maximum overlap (33.1% IoU achieved)

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux / macOS

pip install -r requirements.txt
```

Download additional resources automatically in notebooks:
- Broden dataset for Network Dissection
- ImageNet sample images for CAM/LIME analysis

## Running

1. **Network Dissection** — open `network_dissection.ipynb`, run all cells to analyze neuron concepts and generate comparative visualizations.

2. **Grad-CAM Analysis** — open `grad_cam_analysis.ipynb`, run all cells to generate heatmaps using three CAM variants on ImageNet samples.

3. **LIME Explanations** — open `lime_explanations.ipynb`, run all cells to optimize LIME parameters and compute IoU scores against Grad-CAM.

## Key Results

| Method | Avg. IoU | Processing Time | Strengths |
|--------|----------|-----------------|-----------|
| Grad-CAM | - | ~2 min | Fast, class-specific |
| AblationCAM | - | ~3 min | Better localization |
| ScoreCAM | - | ~4 min | High quality | 
| LIME | **33.1%** | ~3 sec | Model-agnostic |

### Key Insights
- **Deeper layers** learn more abstract concepts (279-313 unique vs 65-68 in early layers)
- **Model specialization**: ImageNet focuses on objects, Places365 on scenes
- **Concept overlap**: 28.99% Jaccard similarity between models
- **XAI trade-offs**: Speed vs explanation quality varies significantly

## References (techniques and frameworks used)

- Network Dissection: [CLIP-dissect framework](https://github.com/Trustworthy-ML-Lab/CLIP-dissect)
- Grad-CAM variants: [pytorch-grad-cam library](https://github.com/jacobgil/pytorch-grad-cam)
- LIME: [Local Interpretable Model-agnostic Explanations](https://github.com/marcotcr/lime)
- Broden Dataset: [MIT Dissect Dataset](http://netdissect.csail.mit.edu/)
