
import os
import zipfile
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

from tensorflow.keras.preprocessing import image

from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
model = load_model("medicinal_plant_mobilenet.h5")


from tensorflow.keras.preprocessing.image import ImageDataGenerator

data_dir = "./data"   # your extracted dataset folder
img_height, img_width = 224, 224
batch_size = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

validation_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

class_labels = list(validation_generator.class_indices.keys())

# # --- STEP 2: Give ZIP File Path (VS Code) ---
# zip_path = r"C:\Users\avika\OneDrive\STUDY\coding\coding\Python\Segmented Medicinal Leaf Images.zip"   # <-- update this path
# print("Using ZIP file:", zip_path)

# # --- STEP 3: Extract ZIP ---
# extract_path = "./data"
# os.makedirs(extract_path, exist_ok=True)

# with zipfile.ZipFile(zip_path, 'r') as zip_ref:
#     zip_ref.extractall(extract_path)

# print("Extraction complete!")

# # --- STEP 4: Verify ---
# for root, dirs, files in os.walk(extract_path):
#     print("Found folders:", dirs)
#     break

# # --- STEP 5: Parameters ---
# data_dir = extract_path
# img_height, img_width = 224, 224
# batch_size = 32
# initial_epochs = 10
# fine_tune_epochs = 20

# # --- STEP 6: Data Preprocessing (Optimized Augmentation) ---
# datagen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=25,
#     width_shift_range=0.15,
#     height_shift_range=0.15,
#     zoom_range=0.15,
#     horizontal_flip=True,
#     vertical_flip=False,
#     validation_split=0.2
# )

# train_generator = datagen.flow_from_directory(
#     data_dir,
#     target_size=(img_height, img_width),
#     batch_size=batch_size,
#     class_mode='categorical',
#     subset='training'
# )

# validation_generator = datagen.flow_from_directory(
#     data_dir,
#     target_size=(img_height, img_width),
#     batch_size=batch_size,
#     class_mode='categorical',
#     subset='validation',
#     shuffle=False
# )

# # --- STEP 7: Build Model ---
# base_model = MobileNet(weights='imagenet', include_top=False,
#                        input_shape=(img_height, img_width, 3))

# x = base_model.output
# x = GlobalAveragePooling2D()(x)
# x = Dropout(0.4)(x)
# predictions = Dense(train_generator.num_classes, activation='softmax')(x)

# model = Model(inputs=base_model.input, outputs=predictions)

# # Freeze base layers initially
# for layer in base_model.layers:
#     layer.trainable = False

# # --- STEP 8: Initial Training ---
# model.compile(optimizer=Adam(learning_rate=0.001),
#               loss='categorical_crossentropy',
#               metrics=['accuracy'])

# history_initial = model.fit(
#     train_generator,
#     epochs=initial_epochs,
#     validation_data=validation_generator
# )

# # --- STEP 9: Fine-tune (Unlock last 50 layers) ---
# for layer in base_model.layers[-50:]:
#     layer.trainable = True

# model.compile(optimizer=Adam(learning_rate=0.00005),
#               loss='categorical_crossentropy',
#               metrics=['accuracy'])

# callbacks = [
#     ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, min_lr=1e-7, verbose=1),
#     EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
#     ModelCheckpoint("best_model.h5", monitor='val_accuracy', save_best_only=True, verbose=1)
# ]

# history_fine = model.fit(
#     train_generator,
#     epochs=initial_epochs + fine_tune_epochs,
#     initial_epoch=initial_epochs,
#     validation_data=validation_generator,
#     callbacks=callbacks
# )

# # --- STEP 10: Save Final Model ---
# model.save("medicinal_plant_mobilenet.h5")
# print("Final model saved successfully!")


 








############################################################
# 1️⃣  EVALUATION ON VALIDATION DATA  (SAME FILE VERSION)
############################################################

val_loss, val_accuracy = model.evaluate(validation_generator, verbose=1)
print(f"\nValidation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f}")

############################################################
# 2️⃣  CLASSIFICATION REPORT
############################################################

validation_generator.reset()
steps = int(np.ceil(validation_generator.samples / batch_size))

predictions_val = model.predict(validation_generator, steps=steps, verbose=1)

predicted_classes = np.argmax(predictions_val, axis=1)
true_classes = validation_generator.classes
class_labels = list(validation_generator.class_indices.keys())

print("\n📊 Classification Report:")
print(classification_report(true_classes, predicted_classes, target_names=class_labels))


############################################################
# 3️⃣  VALIDATION-ONLY PLOTS (NO TRAINING HISTORY NEEDED)
############################################################

import seaborn as sns
from sklearn.metrics import confusion_matrix

# ⭐ 3A — Simple accuracy/loss bar chart
plt.figure(figsize=(6,4))
plt.bar(["Accuracy", "Loss"], [val_accuracy, val_loss])
plt.title("Validation Accuracy & Loss")
plt.ylabel("Value")
plt.show()

# ⭐ 3B — Class distribution in validation set
unique, counts = np.unique(true_classes, return_counts=True)
plt.figure(figsize=(12,5))
plt.bar(unique, counts)
plt.title("Class Distribution (Validation Set)")
plt.xlabel("Class Index")
plt.ylabel("Image Count")
plt.show()

# ⭐ 3C — Confusion Matrix
cm = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(14,10))
sns.heatmap(cm, cmap='Blues', annot=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


############################################################
# 5️⃣  INSPECT DATASET FOLDER (KEEP SAME)
############################################################

main_folder = "./data"   # same folder used in training

print("\n📂 Classes inside dataset:")
classes = os.listdir(main_folder)

for idx, cls in enumerate(classes, 1):
    cls_path = os.path.join(main_folder, cls)
    if os.path.isdir(cls_path):
        num_images = len([
            f for f in os.listdir(cls_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.avif'))
        ])
        print(f"{idx}. {cls} — {num_images} images")

print("\n🔍 Sample files from first 5 classes:")
for cls in classes[:5]:
    cls_path = os.path.join(main_folder, cls)
    if os.path.isdir(cls_path):
        files = [
            f for f in os.listdir(cls_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.avif'))
        ][:3]
        print(f"{cls}: {files}")


############################################################
# 6️⃣  PREDICT SINGLE IMAGE  (SAME FILE VERSION)
############################################################

test_image_path = r"C:\Users\avika\OneDrive\STUDY\coding\coding\Python\guava.jpg"  # change image path

print(f"\n🔍 Predicting image: {test_image_path}")

img = image.load_img(test_image_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

pred = model.predict(img_array)
class_index = np.argmax(pred)

print("\n🔮 Predicted Class:", class_labels[class_index])
print("\n📊 Prediction Probabilities:", pred[0])
