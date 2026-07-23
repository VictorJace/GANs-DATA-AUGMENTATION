import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import pathlib
import os
import time
 
# =========================
# CONFIG
# =========================
IMAGE_SIZE = 128
LATENT_DIM = 100
BATCH_SIZE = 32
EPOCHS = 50

# =========================
# DATASET (⚡ SPEED FIX ADDED HERE)
# =========================
data_dir = pathlib.Path("dataset/PetImages_Clean")

list_ds = tf.data.Dataset.list_files(str(data_dir/"*/*"))

def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = (img / 127.5) - 1.0
    return img

dataset = list_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

# ⚡ SPEED BOOST: CACHE DATASET IN MEMORY
dataset = dataset.cache()

dataset = dataset.shuffle(2000)
dataset = dataset.batch(BATCH_SIZE, drop_remainder=True)
dataset = dataset.prefetch(tf.data.AUTOTUNE)

print("Dataset batch shape:")
for batch in dataset.take(1):
    print(batch.shape)

# =========================
# GENERATOR
# =========================
def build_generator():
    model = tf.keras.Sequential(name="Generator")

    model.add(layers.Input(shape=(LATENT_DIM,)))
    model.add(layers.Dense(8 * 8 * 256))
    model.add(layers.Reshape((8, 8, 256)))

    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.UpSampling2D())
    model.add(layers.Conv2D(128, 3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.UpSampling2D())
    model.add(layers.Conv2D(64, 3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.UpSampling2D())
    model.add(layers.Conv2D(32, 3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.UpSampling2D())
    model.add(layers.Conv2D(16, 3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU(0.2))

    model.add(layers.Conv2D(3, 3, padding="same", activation="tanh"))

    return model


# =========================
# DISCRIMINATOR
# =========================
def build_discriminator():
    model = tf.keras.Sequential(name="Discriminator")

    model.add(layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3)))

    model.add(layers.Conv2D(64, 3, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(128, 3, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(256, 3, strides=2, padding="same"))
    model.add(layers.LeakyReLU(0.2))
    model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation="sigmoid"))

    return model


# =========================
# MODELS
# =========================
generator = build_generator()
discriminator = build_discriminator()

# =========================
# OPTIMIZERS
# =========================
generator_optimizer = tf.keras.optimizers.Adam(0.0002, beta_1=0.5)
discriminator_optimizer = tf.keras.optimizers.Adam(0.0002, beta_1=0.5)

# =========================
# LOSS
# =========================
cross_entropy = tf.keras.losses.BinaryCrossentropy()

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    return real_loss + fake_loss


# =========================
# DIRECTORIES
# =========================
checkpoint_dir = "checkpoints"
image_dir = "generated_images"
log_dir = "logs/gan"

os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs(image_dir, exist_ok=True)
os.makedirs(log_dir, exist_ok=True)

# =========================
# TENSORBOARD
# =========================
summary_writer = tf.summary.create_file_writer(log_dir)
global_step = tf.Variable(0, trainable=False, dtype=tf.int64)

# =========================
# CHECKPOINT SYSTEM
# =========================
checkpoint = tf.train.Checkpoint(
    generator=generator,
    discriminator=discriminator,
    generator_optimizer=generator_optimizer,
    discriminator_optimizer=discriminator_optimizer
)

checkpoint_manager = tf.train.CheckpointManager(
    checkpoint,
    directory=checkpoint_dir,
    max_to_keep=5
)

if checkpoint_manager.latest_checkpoint:
    checkpoint.restore(checkpoint_manager.latest_checkpoint)
    print("✅ Restored from:", checkpoint_manager.latest_checkpoint)
else:
    print("🆕 Starting fresh training")

# =========================
# FIXED NOISE
# =========================
fixed_noise = tf.random.normal([16, LATENT_DIM])

# =========================
# LOSS TRACKING
# =========================
d_losses = []
g_losses = []
best_g_loss = float("inf")

# =========================
# IMAGE SAVER
# =========================
def save_generated_images(epoch):
    predictions = generator(fixed_noise, training=False)
    predictions = (predictions + 1) / 2.0

    fig = plt.figure(figsize=(4, 4))

    for i in range(16):
        plt.subplot(4, 4, i + 1)
        plt.imshow(predictions[i])
        plt.axis("off")

    plt.tight_layout()

    path = os.path.join(image_dir, f"epoch_{epoch+1:03d}.png")
    plt.savefig(path)

    plt.close('all')  # ⚡ SPEED FIX

# =========================
# LOSS GRAPH (⚡ OPTIMIZED)
# =========================
def save_loss_graph():
    plt.figure(figsize=(10, 5))
    plt.plot(d_losses, label="Discriminator Loss")
    plt.plot(g_losses, label="Generator Loss")
    plt.title("GAN Training Loss Over Time")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    path = os.path.join(image_dir, "loss_graph.png")
    plt.savefig(path)

    plt.close('all')  # ⚡ SPEED FIX


# =========================
# TRAIN STEP
# =========================
@tf.function
def train_step(images):
    global_step.assign_add(1)

    noise = tf.random.normal([BATCH_SIZE, LATENT_DIM])

    with tf.GradientTape() as disc_tape:
        fake_images = generator(noise, training=True)
        real_output = discriminator(images, training=True)
        fake_output = discriminator(fake_images, training=True)
        d_loss = discriminator_loss(real_output, fake_output)

    grads_d = disc_tape.gradient(d_loss, discriminator.trainable_variables)
    discriminator_optimizer.apply_gradients(zip(grads_d, discriminator.trainable_variables))

    with tf.GradientTape() as gen_tape:
        fake_images = generator(noise, training=True)
        fake_output = discriminator(fake_images, training=True)
        g_loss = generator_loss(fake_output)

    grads_g = gen_tape.gradient(g_loss, generator.trainable_variables)
    generator_optimizer.apply_gradients(zip(grads_g, generator.trainable_variables))

    with summary_writer.as_default():
        tf.summary.scalar("d_loss", d_loss, step=global_step)
        tf.summary.scalar("g_loss", g_loss, step=global_step)

    return d_loss, g_loss


# =========================
# TRAIN LOOP
# =========================
def train(dataset, epochs):
    global best_g_loss

    for epoch in range(epochs):
        start = time.time()

        for image_batch in dataset:
            d_loss, g_loss = train_step(image_batch)

        d_losses.append(float(d_loss))
        g_losses.append(float(g_loss))

        checkpoint_manager.save()

        # ⚡ LESS FREQUENT GRAPH SAVING (BIG SPEED BOOST)
        if (epoch + 1) % 5 == 0:
            save_generated_images(epoch)
            save_loss_graph()

        if g_loss < best_g_loss:
            best_g_loss = g_loss
            print("🏆 New best generator saved!")
            generator.save("best_generator.keras")

        print(f"Epoch {epoch+1}/{epochs} | "
              f"D Loss: {d_loss:.4f} | G Loss: {g_loss:.4f} | "
              f"Time: {time.time() - start:.2f}s")


# =========================
# START TRAINING
# =========================
train(dataset, EPOCHS)