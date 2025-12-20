# data_augmentation.py
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ===========================
# PATHS
# ===========================
BASE_DIR = "dataset"
TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR   = os.path.join(BASE_DIR, "valid")
TEST_DIR  = os.path.join(BASE_DIR, "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# ======================================================
# TRAIN AUGMENTATION
# ======================================================
def get_train_datagen():
    return ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=10,
        brightness_range=(0.85, 1.15),
        width_shift_range=0.02,
        height_shift_range=0.02,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest"
    )

# ======================================================
# VALIDATION / TEST (NO AUGMENTATION)
# ======================================================
def get_val_test_datagen():
    return ImageDataGenerator(
        rescale=1.0 / 255
    )

# ======================================================
# OPTIONAL: QUICK SANITY CHECK
# ======================================================
if __name__ == "__main__":
    train_gen = get_train_datagen().flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical"
    )

    print("Classes:", train_gen.class_indices)