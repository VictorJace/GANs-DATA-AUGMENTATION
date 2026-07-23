from model import build_generator, build_discriminator
import tensorflow as tf

generator = build_generator()
discriminator = build_discriminator()

generator.summary()
discriminator.summary()

noise = tf.random.normal([1, 100])
fake_image = generator(noise)

print("Generated image shape:", fake_image.shape)