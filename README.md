# WeCAViT · Pneumonia detection in chest X-rays

**95.02% F1, 97.95% recall and 86.33% specificity on PneumoniaMNIST.** I built WeCAViT to study a trade-off in X-ray classification. How many pneumonia cases can a model pick up while still correctly clearing healthy images?

[IEEE ICICIP 2025 paper](https://doi.org/10.1109/ICICIP64458.2025.10898141) · [Model](model/ewcavit.py) · [Comparisons](experiments/) · [Ablations](ablation_studies/)

## What changed the result

Across **17 ablation experiments**, one of the most useful changes was the order of two operations. Moving batch normalization before attention raised accuracy from **89.58% to 93.59%**, a gain of 4.01 percentage points.

| PneumoniaMNIST metric | Reported result |
| --- | ---: |
| Accuracy | 93.59% |
| Precision | 92.27% |
| Recall | 97.95% |
| Specificity | 86.33% |
| F1 | 95.02% |

The next-highest specificity in the comparison was 81.62%. That 4.71-point difference amounts to about 47 fewer false positives per 1,000 healthy images at the reported operating points. These are benchmark results. Clinical performance would need a separate evaluation.

I also fine-tuned the model on a separate COVID-19 chest X-ray dataset and evaluated it with five-fold cross-validation. The table above covers PneumoniaMNIST only.

## How the model works

1. **Extract features at different scales.** VGG-16, ResNet-50 and MobileNetV3 encode the same image. Each branch decodes its features back to a common spatial resolution.
2. **Normalize and apply attention.** Batch normalization precedes [CBAM](model/CBAM.py), which weights channels and spatial locations.
3. **Fuse the branches.** A weighted sum feeds a Swin Transformer. A linear head maps its 768-dimensional representation to two class scores.

The checked-in [`EWCAT.forward`](model/ewcavit.py) assigns one third to each branch. That describes this implementation. The archived experiments include several configurations, and the exact weights for the reported run have not been independently verified.

## Reading the experiments

- Start with [the model-comparison notebook](experiments/medmnist-comparison%20%282%29.ipynb) for the baseline evaluation.
- The [ablation notebooks](ablation_studies/) retain their earlier EWCAT filenames. Some experiments have multiple saved versions. The [original environment notes](ablation_studies/ABL_README.txt) specify Kaggle with a P100 GPU.
- For a local forward pass, install compatible versions of PyTorch and torchvision. The current `requirements.txt` is a placeholder. Run from `model/` so that the local `CBAM` import resolves. The first run downloads pretrained weights.

```python
import torch
from ewcavit import EWCAT

model = EWCAT().eval()
with torch.inference_mode():
    logits = model(torch.zeros(1, 3, 224, 224))
print(logits.shape)  # expected: torch.Size([1, 2])
```

This checks the model interface. Reproducing the scores also requires the experiment data, preprocessing and trained parameters.

## Publication

Arnur Jumabekov and Maryam Yashtini. [WeCAViT: A Weighted CNN model for Pneumonia Detection in Chest X-rays](https://doi.org/10.1109/ICICIP64458.2025.10898141). IEEE ICICIP 2025, pp. 300–307.

<details>
<summary>BibTeX</summary>

```bibtex
@INPROCEEDINGS{10898141,
  author={Jumabekov, Arnur and Yashtini, Maryam},
  booktitle={2025 13th International Conference on Intelligent Control and Information Processing (ICICIP)}, 
  title={WeCAViT: A Weighted CNN model for Pneumonia Detection in Chest X-rays}, 
  year={2025},
  volume={},
  number={},
  pages={300-307},
  keywords={Visualization;Pediatrics;Pneumonia;Accuracy;Transformers;Feature extraction;Convolutional neural networks;Reliability;X-ray imaging;Medical diagnostic imaging;Pneumonia detection;Chest X-rays;Weighted CNNs;Attention Mechanism;Visual Transformers},
  doi={10.1109/ICICIP64458.2025.10898141}}
```

</details>
