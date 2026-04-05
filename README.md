# Plant Disease Detection using Transfer Learning 

**Course:** Deep Learning / Machine Learning Lab  
**Assignment:** Lab Assignment 2 - Pretrained Model Implementation  
**Student:** Pranaykarmankar  
**Student ID:** 202301100014  

## 📌 Project Overview
This repository contains my implementation of an image-based plant disease detection system using deep learning. The objective of this project was to study a research paper on plant disease classification and recreate its methodology using modern transfer learning techniques. 

Instead of training a heavy model from scratch, I utilized a pre-trained **MobileNetV2** model and fine-tuned it to classify healthy and diseased plant leaves with high accuracy.

## 📖 Reference Research Paper
* **Title:** Using Deep Learning for Image-Based Plant Disease Detection
* **Authors:** Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016).


## Dataset
I used the open-source **PlantVillage** dataset, accessed directly via TensorFlow Datasets (`tfds`).
* **Total Images:** ~54,300
* **Classes:** 38 unique crop-disease pairs (including healthy leaves)
* **Link:** [TensorFlow Datasets - PlantVillage](https://www.tensorflow.org/datasets/catalog/plant_village)

## 🛠️ Methodology & Tech Stack
* **Environment:** Google Colab
* **Frameworks:** Python, TensorFlow, Keras, NumPy, Matplotlib, Scikit-learn
* **Base Model:** MobileNetV2 (Pre-trained on ImageNet)
* **Training Phases:**
  1. **Feature Extraction:** Froze the base model and trained a custom top-layer classifier using the `Adam` optimizer (Learning Rate = 0.001) for fast initial convergence. Regularized with 20% Dropout.
  2. **Fine-Tuning:** Unfroze the top layers of the base model (layer 100 onwards) and trained with a very low learning rate (`RMSprop`, 1e-5) to optimize weights for the specific leaf dataset without catastrophic forgetting.

## Results & Performance
By utilizing MobileNetV2, the model achieved rapid convergence while remaining lightweight and computationally efficient. 
* **Validation Accuracy:** Reached highly competitive accuracy (~85-90%+) within just 10 total epochs.
* **Feature Visualization:** Successfully visualized the internal feature maps of the early convolutional layers to observe how the network detects edges and textures in the plant leaves.

##  How to Run the Code
1. Open the Jupyter Notebook: `Lab_Assignment_2_Submission.ipynb`
2. You can run this notebook directly in your browser using Google Colab.
3. Click the **"Open in Colab"** badge at the top of the notebook file (if applicable).
4. Run the cells sequentially. Note: The first cell will download the ~800MB PlantVillage dataset.
