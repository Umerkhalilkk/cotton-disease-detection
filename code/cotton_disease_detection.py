"""
Cotton Disease Detection using Machine Learning

Classifies cotton leaf images into four categories — Bacterial Blight,
Curl Virus, Fusarium Wilt, and Healthy — using a custom CNN and a
MobileNetV2 transfer learning model.

Dataset: Kaggle Cotton Disease Dataset
https://www.kaggle.com/datasets/janmejaybhoi/cotton-disease-dataset
"""

import zipfile, os
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import cv2
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# STEP 0: UNZIP DATASET & FIX FOLDER PATH
# ==========================================
zip_path = '/content/archive.zip'  # update to your local dataset zip path
BASE_DIR = './cotton_data'
DATA_DIR = BASE_DIR  # update if the extracted dataset sits in a nested subfolder

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(BASE_DIR)

# ==========================================
# STEP 1: DATA LOADING (80/20 SPLIT)
# ==========================================
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
EPOCHS = 15

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset='training',
    seed=123, image_size=IMG_SIZE, batch_size=BATCH_SIZE)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset='validation',
    seed=123, image_size=IMG_SIZE, batch_size=BATCH_SIZE)

class_names = train_dataset.class_names
num_classes = len(class_names)

# ==========================================
# STEP 2: EDA
# ==========================================

# Class Distribution Bar Chart
class_counts = {name: len(os.listdir(os.path.join(DATA_DIR, name)))
                for name in class_names}
sns.barplot(x=list(class_counts.keys()),
            y=list(class_counts.values()), palette='viridis')
plt.title('Class Distribution')
plt.savefig('results/class_distribution.png')
plt.show()

# Pixel Intensity Histogram
for images, labels in train_dataset.take(1):
    sample_img = images[0].numpy().astype('uint8')
    break

for i, col in enumerate(('r', 'g', 'b')):
    hist = cv2.calcHist([sample_img], [i], None, [256], [0, 256])
    plt.plot(hist, color=col)
plt.title('RGB Pixel Intensity Histogram')
plt.savefig('results/pixel_intensity_histogram.png')
plt.show()

# ==========================================
# STEP 3: DATA AUGMENTATION
# ==========================================
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal_and_vertical'),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
])

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(AUTOTUNE)

# ==========================================
# STEP 4: MODEL 1 - CUSTOM CNN
# ==========================================
custom_cnn = tf.keras.Sequential([
    data_augmentation,
    tf.keras.layers.Rescaling(1. / 255),
    tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

custom_cnn.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy'])

history_cnn = custom_cnn.fit(
    train_dataset, validation_data=val_dataset, epochs=EPOCHS)

# ==========================================
# STEP 5: MODEL 2 - TRANSFER LEARNING (MobileNetV2)
# ==========================================
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
transfer_model = tf.keras.Model(inputs, outputs)

transfer_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy'])

history_transfer = transfer_model.fit(
    train_dataset, validation_data=val_dataset, epochs=EPOCHS)

# ==========================================
# STEP 6: EVALUATION
# ==========================================
y_true, y_pred_probs = [], []
for images, labels in val_dataset:
    y_true.extend(labels.numpy())
    y_pred_probs.extend(transfer_model.predict(images, verbose=0))

y_pred = np.argmax(y_pred_probs, axis=1)
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Cotton Disease Confusion Matrix')
plt.savefig('results/confusion_matrix.png')
plt.show()
