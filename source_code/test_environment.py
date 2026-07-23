import tensorflow as tf
import numpy as np

print("=" * 50)
print("GAN Project Environment Test")
print("=" * 50)

print(f"TensorFlow Version: {tf.__version__}")
print(f"NumPy Version: {np.__version__}")

print("GPU Devices:", tf.config.list_physical_devices('GPU'))
print("CPU Devices:", tf.config.list_physical_devices('CPU'))

print("\nEnvironment setup successful!")