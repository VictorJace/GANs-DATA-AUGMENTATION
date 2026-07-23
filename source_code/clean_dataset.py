from PIL import Image
import os

SOURCE = "dataset/PetImages"
DEST = "dataset/PetImages_Clean"

count = 0
skipped = 0

for category in ["Cat", "Dog"]:

    src_folder = os.path.join(SOURCE, category)
    dst_folder = os.path.join(DEST, category)

    os.makedirs(dst_folder, exist_ok=True)

    for filename in os.listdir(src_folder):

        src_path = os.path.join(src_folder, filename)

        try:
            with Image.open(src_path) as img:

                img = img.convert("RGB")

                dst_path = os.path.join(dst_folder, filename)

                img.save(dst_path, "JPEG", quality=95)

                count += 1

        except Exception:

            skipped += 1

print("Images copied:", count)
print("Images skipped:", skipped)