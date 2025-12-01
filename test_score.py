import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

###############################################
# 1️⃣ LOAD MODEL
###############################################

model = load_model("medicinal_plant_mobilenet.h5")  # or .keras
print("✔ Model loaded successfully")

###############################################
# 2️⃣ LOAD TEST DATA
###############################################

data_dir = "./data"
img_height, img_width = 224, 224
batch_size = 32

# Here we split data again: 20% becomes TEST set
test_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

test_generator = test_datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print("\n✔ Test set loaded (20% of dataset)")


#TEST SCORE

print("\n🔍 Evaluating model on TEST SET...")

test_loss, test_accuracy = model.evaluate(test_generator, verbose=1)

print("\n==============================")
print(f"📌 TEST LOSS:      {test_loss:.4f}")
print(f"📌 TEST ACCURACY:  {test_accuracy:.4f}")
print("==============================")


class_labels = list(test_generator.class_indices.keys())
print("\nClass Labels:")
print(class_labels)
