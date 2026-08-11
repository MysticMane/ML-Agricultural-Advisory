# AI-Based Plant Disease Detection and Yield Prediction System

An AI-based agricultural system that combines plant identification, multi-label disease detection, disease severity estimation, and crop yield prediction into a unified pipeline.

The system is designed to work with real-world plant images and aims to estimate how detected disease pressure can affect potential crop yield.

---

## Project Overview

Traditional agricultural disease detection and yield prediction systems often treat these tasks independently.

This project attempts to connect them into a single pipeline:

Image
↓
Preprocessing
↓
EfficientNetV2-S
↓
Plant Classification + Disease Detection
↓
Multi-Crop Inference
↓
Disease Pressure Index (DPI)
↓
Yield Prediction
↓
Disease-Adjusted Final Yield

The project uses deep learning for image-based disease detection and machine learning for tabular crop-yield prediction.

---

## Key Features

- Plant identification from crop images
- Multi-label disease detection
- Detection of multiple diseases affecting the same plant
- Multi-crop inference for improved robustness
- Disease Pressure Index (DPI)
- Disease severity estimation
- Crop yield prediction using environmental and soil information
- Disease-based yield adjustment
- Transfer learning using EfficientNetV2-S
- Evaluation using classification metrics and confusion matrices

---

# System Architecture

The current unified architecture uses a shared CNN backbone with two output heads.

                    Input Image
                         |
                  Preprocessing
                         |
                  224 × 224 RGB
                         |
                  Normalization
                         |
                  EfficientNetV2-S
                  Shared Backbone
                    /          \
                   /            \
          Plant Classification   Disease Detection
              Head                  Head
                |                     |
             Softmax               Sigmoid
                |                     |
          Plant Prediction      Multiple Diseases
                                      |
                              Multi-Crop Aggregation
                                      |
                                     DPI
                                      |
                              Severity Estimation
                                      |
                              Yield Prediction Model
                                      |
                              Disease-Adjusted Yield
