from tf_keras.models import load_model  # TensorFlow is required for Keras to work
from PIL import Image, ImageOps  # Install pillow instead of PIL
import numpy as np
from os import scandir

# Disable scientific notation for clarity
np.set_printoptions(suppress=True)

# Load the model
model = load_model("model/keras_model.h5", compile=False)

# Load the labels
class_names = open("model/labels.txt", "r").readlines()

# Create the array of the right shape to feed into the keras model
# The 'length' or number of images you can put into the array is
# determined by the first position in the shape tuple, in this case 1
data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)

size = (224, 224)

images_guessed = [0] * len(class_names)
correct_guesses = [0] * len(class_names)

for idx in range(len(class_names)):
    images = scandir("images/" +class_names[idx].strip().split(" ")[1]);
    for entry in images:
        if entry.is_file():
            image = Image.open(entry.path).convert("RGB")
            image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
            image_array = np.asarray(image)
            normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
            data[0] = normalized_image_array

            prediction = model.predict(data)
            index = np.argmax(prediction)

            images_guessed[idx] += 1
            if index == idx:
                correct_guesses[idx] += 1

total_guessed = 0
total_correct = 0
for idx in range(len(class_names)):
    print(class_names[idx][2:-1] + " "  + format(correct_guesses[idx]/images_guessed[idx]*100))
    total_guessed += images_guessed[idx]
    total_correct += correct_guesses[idx]
print("Total " + format(total_correct/total_guessed*100))
    