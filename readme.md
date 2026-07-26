# Cotton Disease Detection Using Machine Learning

An automated cotton leaf disease classification system using a custom Convolutional Neural Network (CNN) and a MobileNetV2 transfer learning model. Classifies leaf images into four categories: Bacterial Blight, Curl Virus, Fusarium Wilt, and Healthy.

Built for the Artificial Intelligence and Machine Learning Lab (Complex Engineering Activity), BS Robotics and Intelligent Systems, Bahria University Karachi Campus (BS RIS-6A, Spring 2026), under Miss Laila Nadeem.

## Team

- Muhammad Umer — 02-239232-023
- Muhammad Ashhad Usmani — 02-239232-008

## Overview

Cotton is one of the most economically significant crops globally, and its yield is frequently threatened by diseases like Bacterial Blight, Curl Virus, and Fusarium Wilt. Manual inspection by agricultural experts is time-consuming, expensive, and difficult to scale. This project automates disease detection directly from leaf photographs, aiming to support faster, more reliable diagnosis in precision agriculture.

## Dataset

Source: [Kaggle Cotton Disease Dataset](https://www.kaggle.com/datasets/janmejaybhoi/cotton-disease-dataset)

- 1,710 labeled RGB leaf images across 4 classes
- `bacterial_blight` (447 images), `curl_virus` (419), `fussarium_wilt` (419), `healthy` (425)
- Split 80/20 into training (1,368 images) and validation (342 images), seed=123

Download the dataset from the link above and place the extracted folder locally before running the script — it is not included in this repository.

## Methodology

The pipeline follows six stages:

1. **Data Collection** — dataset extracted automatically via Python's `zipfile` module
2. **Exploratory Data Analysis (EDA)** — class distribution bar chart, sample image grid per class, and an RGB pixel intensity histogram
3. **Feature Engineering** — images resized to 224×224, with augmentation (RandomFlip, RandomRotation, RandomZoom) applied via Keras preprocessing layers; pipeline optimized with `tf.data` caching, shuffling, and prefetching
4. **Model 1 — Custom CNN** — three convolutional blocks (32, 64, 128 filters) with max pooling, followed by a dense layer, dropout, and softmax output
5. **Model 2 — Transfer Learning (MobileNetV2)** — MobileNetV2 pre-trained on ImageNet, frozen as a feature extractor, with global average pooling, dropout, and a dense softmax head
6. **Evaluation** — both models assessed with accuracy, precision, recall, F1-score, and a confusion matrix

Both models were trained for 15 epochs with a batch size of 32.

## Repository structure

```
cotton_disease_detection.py    Full pipeline — data loading, EDA, augmentation, both models, evaluation
docs/
  cotton_disease_report.docx    Full project report
results/
  class_distribution.png        Class distribution bar chart
  pixel_intensity_histogram.png RGB pixel intensity histogram
  confusion_matrix.png          MobileNetV2 confusion matrix
```

## Requirements

```bash
pip install tensorflow matplotlib seaborn numpy opencv-python scikit-learn
```

## Getting started

1. Download the dataset from the [Kaggle link](https://www.kaggle.com/datasets/janmejaybhoi/cotton-disease-dataset) as a zip file.
2. Update the `zip_path` variable near the top of `cotton_disease_detection.py` to point to your local zip file.
3. Run the script:
   ```bash
   python cotton_disease_detection.py
   ```

Best run on a machine with GPU support (the original pipeline was trained on a Google Colab T4 GPU) — CNN and transfer learning training will be slow on CPU alone.

## Results

- Exploratory analysis confirmed a near-balanced dataset across all four classes, reducing the risk of model bias.
- The green color channel dominated pixel intensity values, consistent with healthy, chlorophyll-rich leaf tissue, while the red channel showed a bimodal distribution reflecting diseased tissue coloration.
- Both models were evaluated using a classification report and confusion matrix on the held-out validation set (342 images). MobileNetV2's pre-trained ImageNet features were expected to outperform the custom CNN baseline.

## Conclusion

This project demonstrates a complete pipeline for automated cotton leaf disease detection — from raw image data through preprocessing, augmentation, dual-model training, and evaluation. The balanced dataset and augmentation strategy support robust, unbiased model training, with transfer learning offering a strong foundation for real-world deployment.

## Future work

- Fine-tune MobileNetV2 by unfreezing top layers with a low learning rate
- Evaluate additional architectures (VGG16, EfficientNet) for comparison
- Expand the dataset with field-collected images from Pakistani cotton farms for better real-world generalization
- Package the trained model into a mobile application for on-field use by farmers
- Extend the pipeline to other crops, such as wheat and rice

## References

- Chollet, F. (2021). *Deep Learning with Python* (2nd ed.). Manning Publications.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* Proceedings of the IEEE CVPR.
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning.* MIT Press.
- [TensorFlow Documentation — image_dataset_from_directory](https://www.tensorflow.org/api_docs/python/tf/keras/utils/image_dataset_from_directory)
- [Kaggle Cotton Disease Dataset](https://www.kaggle.com/datasets/janmejaybhoi/cotton-disease-dataset)
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
