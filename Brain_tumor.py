import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models, preprocessing
import streamlit as st

# 1. Data Preprocessing
def load_data(data_dir):
    images, labels = [], []
    label_map = {label: idx for idx, label in enumerate(os.listdir(data_dir))}
    for label in os.listdir(data_dir):
        for image_file in os.listdir(os.path.join(data_dir, label)):
            img_path = os.path.join(data_dir, label, image_file)
            img = preprocessing.image.load_img(img_path, target_size=(224, 224))
            img_array = preprocessing.image.img_to_array(img)
            images.append(img_array)
            labels.append(label_map[label])
    return np.array(images), np.array(labels)

data_dir = 'path_to_your_dataset_directory'  # Update this with the actual dataset path.
X, y = load_data(data_dir)
X = X / 255.0  # Normalize pixel values
y = tf.keras.utils.to_categorical(y)  # One-hot encode labels

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Data Augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
])

# 3. Model Building
def build_custom_model():
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),
        data_augmentation,
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(y.shape[1], activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# 4. Transfer Learning
def build_transfer_model():
    base_model = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    base_model.trainable = False  # Freeze base model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(y.shape[1], activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# 5. Model Training
custom_model = build_custom_model()
transfer_model = build_transfer_model()

custom_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=5, batch_size=32)
transfer_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=5, batch_size=32)

# 6. Model Evaluation
def evaluate_model(model, X_val, y_val):
    y_pred = model.predict(X_val)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_val, axis=1)
    return confusion_matrix(y_true_classes, y_pred_classes), classification_report(y_true_classes, y_pred_classes)

custom_cm, custom_cr = evaluate_model(custom_model, X_val, y_val)
transfer_cm, transfer_cr = evaluate_model(transfer_model, X_val, y_val)

print("Custom Model Confusion Matrix:\n", custom_cm)
print("Custom Model Classification Report:\n", custom_cr)

print("Transfer Model Confusion Matrix:\n", transfer_cm)
print("Transfer Model Classification Report:\n", transfer_cr)

# 7. Model Comparison (can visualize results if needed)
def plot_comparison(custom_model_history, transfer_model_history):
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(custom_model_history.history['accuracy'], label='Custom Model Train Accuracy')
    plt.plot(custom_model_history.history['val_accuracy'], label='Custom Model Val Accuracy')
    plt.plot(transfer_model_history.history['accuracy'], label='Transfer Model Train Accuracy')
    plt.plot(transfer_model_history.history['val_accuracy'], label='Transfer Model Val Accuracy')
    plt.legend()
    plt.title('Model Accuracy Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(custom_model_history.history['loss'], label='Custom Model Train Loss')
    plt.plot(custom_model_history.history['val_loss'], label='Custom Model Val Loss')
    plt.plot(transfer_model_history.history['loss'], label='Transfer Model Train Loss')
    plt.plot(transfer_model_history.history['val_loss'], label='Transfer Model Val Loss')
    plt.legend()
    plt.title('Model Loss Comparison')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.show()

# Assuming we stored the history in custom_model_history and transfer_model_history variables
# plot_comparison(custom_model_history, transfer_model_history)

# 8. Streamlit Application Deployment
st.title("Brain Tumor Classification")

uploaded_file = st.file_uploader("Choose an MRI image...", type="jpg")

if uploaded_file is not None:
    image = preprocessing.image.load_img(uploaded_file, target_size=(224, 224))
    img_array = preprocessing.image.img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    
    prediction = transfer_model.predict(img_array)
    predicted_class = np.argmax(prediction)
    class_names = list(filter(lambda x: os.path.isdir(os.path.join(data_dir, x)), os.listdir(data_dir)))  # Dynamically get class names
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write(f'Predicted Tumor Type: {class_names[predicted_class]} with {np.max(prediction) * 100:.2f}% confidence')
