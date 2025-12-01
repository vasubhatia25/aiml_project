import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

###############################################
# 1️⃣  LOAD MODEL
###############################################

model = load_model("medicinal_plant_mobilenet.h5")   # or .keras if that’s your model
print("✔ Model loaded successfully")


###############################################
# 2️⃣  LOAD CLASS LABELS (from your dataset)
###############################################

data_dir = "./data"
img_height, img_width = 224, 224

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_gen = datagen.flow_from_directory(
    data_dir,
    target_size=(img_height, img_width),
    batch_size=32,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

class_labels = list(val_gen.class_indices.keys())
print("✔ Class labels loaded")


###############################################
# 3️⃣  LOAD TEST IMAGE
###############################################

test_image_path = r"C:\Users\avika\OneDrive\STUDY\coding\coding\Python\guava.jpg"   # change to your test file name
print(f"\n🔍 Predicting: {test_image_path}")

img = image.load_img(test_image_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

###############################################
# 4️⃣  PREDICT
###############################################

pred = model.predict(img_array)
class_index = np.argmax(pred)

print("\n🔮 Predicted Class:", class_labels[class_index])
print("\n📊 Probabilities:\n", pred[0])
