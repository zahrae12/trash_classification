
# Trash Classification Using Deep Learning (ResNet-18)

An image classification project that uses **Transfer Learning with ResNet-18** to automatically identify different types of waste. The project covers the complete deep learning workflow, from dataset preparation and image preprocessing to model training, evaluation, and deployment through an interactive **Streamlit** application.

## Overview

Waste sorting is an important step toward improving recycling and sustainable waste management. This project explores how computer vision and deep learning can help automate the classification of waste images.

Given an image, the trained model predicts one of five waste categories:

- Plastic
- Paper
- Glass
- Cardboard
- Metal

The application displays the predicted category, its confidence score, and a probability distribution across the classes.

## Project Workflow

1. **Dataset preparation:** Load a labeled waste-image dataset organized into class-specific folders.
2. **Image preprocessing:** Resize, crop, and normalize images.
3. **Data augmentation:** Apply random transformations to training images to improve generalization.
4. **Model training:** Adapt a pretrained ResNet-18 model to the five waste categories.
5. **Fine-tuning:** Unfreeze the network and further optimize its weights.
6. **Evaluation:** Monitor validation performance and analyze predictions using classification metrics and a confusion matrix.
7. **Deployment:** Integrate the trained model into a Streamlit web application.

## Dataset

The project uses a publicly available waste-image dataset sourced from GitHub and inspired by the TrashNet dataset.

The images are organized into folders corresponding to their categories. PyTorch's `ImageFolder` utility is used to load images and assign labels automatically based on folder names.

### Dataset Split

| Subset | Percentage | Purpose |
|---|---:|---|
| Training | 80% | Model learning and weight optimization |
| Validation | 20% | Performance monitoring and evaluation |

A separate held-out test set was not used in the reported experimental setup. Therefore, the reported evaluation results refer to the validation set.

## Image Preprocessing and Augmentation

Images are prepared using the following preprocessing operations:

| Operation | Configuration |
|---|---|
| Resize | 256 × 256 pixels |
| Crop | 224 × 224 pixels |
| Normalization Mean | `[0.485, 0.456, 0.406]` |
| Normalization Std | `[0.229, 0.224, 0.225]` |

The normalization values correspond to those used with ImageNet-pretrained models.

To increase the diversity of training examples, the following augmentations are applied exclusively to training images:

- Random rotation (up to 30 degrees).
- Random affine transformations, including translation, scaling, and shearing.
- Random horizontal flipping (50% probability).
- Color jitter for brightness, contrast, and saturation.

Validation images are not randomly augmented to ensure consistent evaluation.

## Model Architecture

The project uses **ResNet-18**, pretrained on ImageNet, through transfer learning.

The original final fully connected layer, which produces 1,000 ImageNet class scores, is replaced with a new layer containing **5 output units**, one for each waste category.

Training is performed in two stages:

### 1. Initial Training

- Freeze the pretrained feature-extraction layers.
- Train only the final fully connected layer.
- Epochs: 15.
- Learning rate: `0.001`.
- Batch size: 32.

### 2. Fine-tuning

- Unfreeze all network layers.
- Continue training to adapt the pretrained weights to the waste dataset.
- Learning rate: `0.0001`.
- Batch size: 32.
- Additional epochs: approximately 10–15, until validation performance stabilizes.

### Optimization

- **Loss Function:** Cross-Entropy Loss.
- **Optimizer:** Adam.
- **Learning Rate Scheduler:** ReduceLROnPlateau.

## Evaluation

The model is evaluated on the validation set using:

- **Accuracy:** Proportion of correctly classified images.
- **Precision:** Reliability of the model's class predictions.
- **Recall:** Ability to identify images belonging to each class.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Analysis of correct predictions and misclassifications across categories.

### Reported Validation Performance

| Metric | Score |
|---|---:|
| Accuracy | 92.7% |
| Precision | 93.0% |
| Recall | 92.7% |
| F1-score | 92.6% |

These are validation results reported during the fine-tuning stage, not results from an independent test set.

The confusion matrix analysis shows that some categories are more difficult to distinguish because of visual similarities. For example, cardboard can be confused with paper, while reflective materials such as plastic, glass, and metal can share similar visual characteristics.

## Streamlit Application

The trained model is integrated into an interactive web application using **Streamlit**.

The application allows users to:

1. Upload an image from their device.
2. Preprocess the image using the same transformations applied during training.
3. Run inference with the trained ResNet-18 network.
4. View the predicted waste category.
5. See the prediction confidence percentage.
6. Explore a probability chart showing the model's scores for all five categories.

## Technologies Used

- **Python** – Main programming language.
- **PyTorch** – Deep learning framework and model training.
- **Torchvision** – ResNet-18, image loading, and transformations.
- **ResNet-18** – Convolutional neural network architecture.
- **Streamlit** – Interactive web application.
- **NumPy / Matplotlib** – Numerical operations and visualizations.

## Getting Started

The exact installation commands and file paths depend on the repository structure. The following is a general setup guide; adjust the entry-point filename and model paths to match your implementation.

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd <YOUR_PROJECT_FOLDER>
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv venv
```

On Windows:

```bash
venv\Scripts\activate
```

On macOS or Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

If the repository contains a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

Otherwise, install the required packages according to the project's imports and environment.

### 4. Run the Streamlit Application

Replace `<APP_FILE>.py` with the actual Streamlit application filename:

```bash
streamlit run <APP_FILE>.py
```

The application should open in your browser at the local address provided by Streamlit.

## Future Improvements

Possible extensions include:

- Adding more waste categories.
- Increasing dataset diversity to improve generalization.
- Evaluating the model on a separate, independent test set.
- Improving recognition of visually similar materials.
- Exploring real-time image classification.
- Integrating the classifier into IoT-enabled smart bins.
