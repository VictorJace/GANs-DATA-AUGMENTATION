import tensorflow as tf
import os

IMAGE_SIZE = (128, 128)

root = "dataset/PetImages_Clean"

bad = []

for folder in ["Cat", "Dog"]:

    folder_path = os.path.join(root, folder)

    for file in os.listdir(folder_path):

        path = os.path.join(folder_path, file)

        try:
            image = tf.io.read_file(path)
            image = tf.image.decode_image(image, channels=3)

        except Exception as e:
            print("BAD:", path)
            print(e)
            bad.append(path)

print()
print("Bad images:", len(bad))  