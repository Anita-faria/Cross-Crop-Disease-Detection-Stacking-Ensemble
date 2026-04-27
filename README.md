# 🌿 Cross-Crop Disease Detection using Stacking Ensemble

> **Machine Learning Project | East West University, Dhaka, Bangladesh**  
> **Author:** Faria Azad Anita

---

## 📌 Overview

Agricultural crop diseases cause massive yield losses worldwide. This project builds a **cross-crop disease detection system** that can identify diseases across **8 different crops** using a **Stacking Ensemble** of deep learning models trained with PyTorch and scikit-learn.

Instead of training a single model per crop, this system uses **transfer learning + stacking** to generalize across multiple crops efficiently.

---

## 🌾 Crops Covered

| # | Crop |
|---|------|
| 1 | 🍚 Rice |
| 2 | 🥭 Mango |
| 3 | 🍅 Tomato |
| 4 | 🍎 Apple |
| 5 | 🥔 Potato |
| 6 | 🍇 Grape |
| 7 | ☕ Coffee |
| 8 | 🌿 Durian |

---

## 🏗️ Architecture — Stacking Ensemble

### Base Models (Level 1)
| Model | Description |
|-------|-------------|
| MobileNetV2 | Lightweight CNN, efficient on mobile |
| EfficientNetB0 | Scalable and accurate CNN |
| SqueezeNet | Very compact CNN architecture |
| ShuffleNetV2 | Fast and efficient for classification |

All base models use **transfer learning** (pretrained on ImageNet) with frozen layers except the final classifier.

### Meta-Learner (Level 2)
| Meta-Learner | Role |
|--------------|------|
| Logistic Regression | Best performer ✅ |
| Random Forest | Compared |
| Gradient Boosting | Compared |
| SVM | Compared |

The base models generate **probability outputs** which are stacked and fed into the meta-learner for final prediction.

---

## 🔬 Methodology

1. **Data Loading** — Kaggle crop leaf disease datasets (train/val/test split)
2. **Preprocessing** — Resize, normalize, augmentation (flip, rotation, noise)
3. **Base Model Training** — Train MobileNetV2, EfficientNetB0, SqueezeNet, ShuffleNetV2
4. **Stacking Features** — Extract probability outputs from all base models
5. **Meta-Learner Training** — Train Logistic Regression on stacked features
6. **Evaluation** — Accuracy, confusion matrix, classification report

---

## 🛠️ Technologies Used

| Category | Tools |
|----------|-------|
| Deep Learning | Python, PyTorch, torchvision |
| Classical ML | scikit-learn |
| Data Processing | NumPy, OpenCV, Matplotlib |
| Environment | Kaggle, Jupyter Notebook |
| Models | MobileNetV2, EfficientNetB0, SqueezeNet, ShuffleNetV2 |

---

## 📂 Repository Structure

```
Cross-Crop-Disease-Detection/
│
├── Notebooks/
│   ├── ml-rice.ipynb
│   ├── ml-mango-leaf.ipynb
│   ├── ml-tomato.ipynb
│   ├── ml-apple.ipynb
│   ├── ml-potato.ipynb
│   ├── ml-grape.ipynb
│   ├── ml-coffee-leaf.ipynb
│   └── durian-leaf.ipynb
│
├── Notebooks_10epoch/
│   ├── ml-coffee_10Epoch.ipynb
│   ├── mango-leaf_10_Epoch.ipynb
│   ├── apple-ml_10_epoch.ipynb
│   ├── tomato-10.ipynb
│   ├── durian_10Epoch.ipynb
│   └── potato-10.ipynb
│
└── README.md
```

---

## 📥 Datasets

All datasets are publicly available on Kaggle:

| Crop | Dataset |
|------|---------|
| Rice | [Rice Leaf Disease Dataset](https://www.kaggle.com/datasets/maimunulkjisan/rice-leaf-datasettrain-test-and-valid) |
| Tomato | [Tomato Disease Dataset](https://www.kaggle.com/datasets/kaustubhb999/tomatoleaf) |
| Apple | [Apple Disease Dataset](https://www.kaggle.com/datasets/showravdhar/apple-disease-dataset) |
| Potato | [Potato Disease Dataset](https://www.kaggle.com/datasets/rizwan123456789/potato-disease-leaf-datasetpld) |
| Grape | [Grape Disease Dataset](https://www.kaggle.com/datasets/rm1000/grape-disease-dataset-original) |
| Coffee | [Coffee Leaf Disease Dataset](https://www.kaggle.com/datasets/noamaanabdulazeem/jmuben-coffee-dataset) |
| Durian | [Durian Leaf Disease Dataset](https://www.kaggle.com/datasets/cthng123/durian-leaf-disease-dataset) |

---

## ⚙️ Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Epochs | 10–20 |
| Batch Size | 32 |
| Input Size | 224×224 |
| Augmentation | Flip, Rotation, Gaussian Noise |
| Device | GPU (CUDA) / CPU |

---

## 👩‍💻 Author

**Faria Azad Anita**  
Undergraduate Student, CSE — East West University, Dhaka, Bangladesh  
📧 faria.azad.anita2001@gmail.com  

---

<p align="center">Made with ❤️ for agricultural AI research</p>
