# 🧠 Brain Tumor MRI Image Classification

This project focuses on classifying brain MRI images into four categories using deep learning techniques:

- Glioma
- Meningioma
- Pituitary Tumor
- No Tumor

Two models are implemented and compared:
1. A custom Convolutional Neural Network (CNN)
2. A fine-tuned EfficientNetB0 (Transfer Learning)

The final system includes model evaluation, comparison, and a Streamlit web application for real-time prediction.

---

## 📂 Project Structure

AIML_P5/ │ ├── dataset/ │   ├── train/ │   ├── valid/ │   └── test/ │ ├── data_preprocessing.py ├── data_augmentation.py ├── train_cnn.py ├── transfer_learning_finetuned.py ├── model_comparison.py ├── app.py │ ├── cnn_model.keras ├── efficientnet_finetuned.keras │ ├── model_comparison_outputs/ │   ├── CNN_confusion_matrix.png │   ├── EfficientNet_confusion_matrix.png │   ├── CNN_roc_curve.png │   ├── EfficientNet_roc_curve.png │   ├── f1_score_comparison.png │   └── comparison_summary.txt │ ├── README.md └── .gitignore

---

## ⚙️ Technologies Used

- Python 3.9+
- TensorFlow / Keras
- EfficientNetB0
- NumPy, Matplotlib, Seaborn
- Scikit-learn
- Streamlit

---

## 🧪 Dataset

The dataset contains MRI images organized into subfolders:

dataset/ ├── glioma ├── meningioma ├── pituitary └── no_tumor

Images are split into training, validation, and testing sets.

---

## 🚀 How to Run the Project

### 1️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
.venv\Scripts\activate         # Windows

2️⃣ Install Dependencies

pip install -r requirements.txt

(If requirements.txt is not present, install manually)

pip install tensorflow streamlit numpy matplotlib seaborn scikit-learn pillow

🏋️ Model Training
Train CNN Model

python retrain_cnn.py

Train Fine-Tuned EfficientNet

python transfer_learning_model.py

📊 Model Evaluation & Comparison

python model_comparison.py

This generates:
Confusion matrices
ROC curves
F1 score comparison
Summary report
Results are saved in:

model_comparison_outputs/

🖥️ Streamlit Web Application

streamlit run app.py

Upload a brain MRI image and get:
Predicted tumor class
Confidence score
Class probabilities
📈 Final Results
Model
Accuracy
F1 Score
CNN
~88%
~0.88
EfficientNet
~95%
~0.95
EfficientNet outperforms CNN and is used in the final deployment.

📌 Notes

Grad-CAM was explored but excluded from final deployment for stability.
EfficientNet preprocessing is handled using preprocess_input.
CNN uses standard rescaling (1./255).
👨‍💻 Author
Sreelakshmi V

📜 License
This project is for educational purposes only.