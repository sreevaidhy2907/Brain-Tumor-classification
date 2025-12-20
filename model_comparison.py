import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.efficientnet import preprocess_input

# ============================
# OUTPUT DIRECTORY
# ============================
OUTPUT_DIR = "model_comparison_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TEST_DIR = "dataset/test"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# ============================
# TEST GENERATORS
# ============================
cnn_test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

effnet_test_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input
).flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

labels = list(cnn_test_gen.class_indices.keys())
print("Class Labels:", labels)

# ============================
# LOAD MODELS
# ============================
cnn_model = load_model("cnn_model.keras")
effnet_model = load_model("efficientnet_finetuned.keras")

# ============================
# EVALUATION FUNCTION
# ============================
def evaluate_model(model, model_name, generator):

    print(f"\nEvaluating {model_name}...")

    loss, acc = model.evaluate(generator, verbose=1)
    print(f"{model_name} Accuracy: {acc:.4f}")

    generator.reset()
    preds = model.predict(generator, verbose=1)

    y_true = generator.classes
    y_pred = np.argmax(preds, axis=1)

    # ============================
    # CLASSIFICATION REPORT
    # ============================
    report = classification_report(y_true, y_pred, target_names=labels)
    print(report)

    with open(f"{OUTPUT_DIR}/{model_name}_classification_report.txt", "w") as f:
        f.write(report)

    # ============================
    # CONFUSION MATRIX
    # ============================
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )
    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{model_name}_confusion_matrix.png")
    plt.close()

    # ============================
    # ROC CURVE (One-vs-Rest)
    # ============================
    plt.figure(figsize=(7, 6))

    for i, class_name in enumerate(labels):
        binary_true = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(binary_true, preds[:, i])
        auc_score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_name} (AUC={auc_score:.2f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} - ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/{model_name}_roc_curve.png")
    plt.close()

    f1 = f1_score(y_true, y_pred, average="weighted")
    return acc, f1


# ============================
# RUN EVALUATIONS
# ============================
cnn_acc, cnn_f1 = evaluate_model(cnn_model, "CNN", cnn_test_gen)
eff_acc, eff_f1 = evaluate_model(effnet_model, "EfficientNet", effnet_test_gen)

# ============================
# F1 SCORE COMPARISON
# ============================
plt.figure(figsize=(6, 5))
plt.bar(["CNN", "EfficientNet"], [cnn_f1, eff_f1])
plt.ylabel("Weighted F1 Score")
plt.title("Model F1 Score Comparison")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/f1_score_comparison.png")
plt.close()

# ============================
# SUMMARY FILE
# ============================
summary = (
    "MODEL COMPARISON SUMMARY\n"
    "========================\n"
    f"CNN Accuracy: {cnn_acc:.4f}\n"
    f"EfficientNet Accuracy: {eff_acc:.4f}\n"
    f"CNN F1 Score: {cnn_f1:.4f}\n"
    f"EfficientNet F1 Score: {eff_f1:.4f}\n"
)

with open(f"{OUTPUT_DIR}/comparison_summary.txt", "w") as f:
    f.write(summary)

print("\nAll comparison plots saved in:", OUTPUT_DIR)