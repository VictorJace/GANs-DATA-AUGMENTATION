import tensorflow as tf
import pathlib

data_dir = pathlib.Path("dataset/PetImages")

list_ds = tf.data.Dataset.list_files(str(data_dir/"*/*"), shuffle=True)

def load_image(file_path):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [128, 128])
    img = (img / 127.5) - 1.0
    return img

def filter_bad(path):
    try:
        img = tf.io.read_file(path)
        tf.image.decode_image(img, channels=3)
        return True
    except:
        return False

list_ds = list_ds.filter(filter_bad)
dataset = list_ds.map(load_image).batch(32)