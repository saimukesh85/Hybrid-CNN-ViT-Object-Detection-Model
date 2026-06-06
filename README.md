# Simplified DEtection TRansformer (DETR) in TensorFlow

A minimal, clean, and educational implementation of the **DEtection TRansformer (DETR)** architecture using TensorFlow and Keras. This project demonstrates how to combine Convolutional Neural Networks (CNNs) for local feature extraction with a Vision Transformer (ViT) for object detection.

---

## 🚀 Key Features

*   **End-to-End Object Detection**: Eliminates the need for hand-crafted components like non-maximum suppression (NMS) anchors.
*   **Hybrid Architecture**: Combines a CNN feature extractor with a sequence-to-sequence Transformer Encoder.
*   **Custom Dataset Pipeline**: Built-in support for the PASCAL VOC 2007 dataset using the COCO annotation format.
*   **Clean Implementation**: Easy-to-understand code structure for educational purposes, focusing on core DETR concepts.

---

## 🛠️ Architecture Overview

The network is composed of three main building blocks:

```mermaid
graph TD
    A[Input Image: 256x256x3] --> B[CNN Feature Extractor]
    B -->|Feature Map: 64x64x128| C[Patch Embedding + Position Embedding]
    C --> D[Vision Transformer Encoder]
    D -->|Encoded Sequence| E[Object Queries]
    E --> F[Class Prediction Head]
    E --> G[Bounding Box Regressor]
```

1.  **CNN Feature Extractor** (`CNNFeatureExtractor`): Downsamples the input image and extracts low-level spatial features.
2.  **Vision Transformer** (`VisionTransformer`): Flattens the feature maps into patches, applies linear projections, prepends a classification token, adds position embeddings, and processes them through self-attention layers.
3.  **DETR Heads** (`DETR`): Maps object queries to classes (using Dense layers + Softmax) and bounding boxes (using Dense layers + Sigmoid).

---

## 📦 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed.

### Installation

1.  **Clone this repository** (or navigate to the project folder):
    ```bash
    cd mini_project
    ```

2.  **Set up a Virtual Environment**:
    ```bash
    # Windows
    python -m venv myenv
    myenv\Scripts\activate

    # macOS/Linux
    python3 -m venv myenv
    source myenv/bin/activate
    ```

3.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

---

## 📂 Dataset Structure

The training pipeline expects the PASCAL VOC 2007 dataset formatted as COCO JSON. Structure your data directory as follows:

```text
mini_project/
├── dataset/
│   ├── images/
│   │   └── train2007/              # JPG images
│   └── annotations/
│       └── pascal_train2007.json   # COCO-format annotation file
├── main.py
└── test.py
```

> [!NOTE]
> Ensure the image filenames in `pascal_train2007.json` match the actual filenames in the `train2007/` folder.

---

## 🏋️ Training and Inference

### 1. Train the Model

To run the training loop (which runs for 50 epochs by default and saves the trained model as `detr_model.tf`):

```bash
python main.py
```

### 2. Verify Setup

To run a quick diagnostic check on Keras configurations and imports:

```bash
python test.py
```

### 3. Inference

To load a trained model and make predictions on a new image, use the `load_and_predict` function in `main.py`:

```python
from main import load_and_predict

pred_logits, pred_boxes = load_and_predict(
    model_path='detr_model.tf',
    image_path='path/to/your/image.jpg'
)
```


