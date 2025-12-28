import os
import random
import shutil

# ======================================
# PATH SESUAI STRUKTUR FOLDER KAMU
# ======================================
BASE_DIR = r"D:\KULIAH INFORMATIKA\Semester 5\Computer Vison\Tess\Tess\dataset"

image_src = os.path.join(BASE_DIR, "images_all")
label_src = os.path.join(BASE_DIR, "labels_all")

image_train = os.path.join(BASE_DIR, "images", "train")
image_val   = os.path.join(BASE_DIR, "images", "val")

label_train = os.path.join(BASE_DIR, "labels", "train")
label_val   = os.path.join(BASE_DIR, "labels", "val")

split_ratio = 0.8   # 80% train, 20% val
seed = 42

# ======================================
# BUAT FOLDER JIKA BELUM ADA
# ======================================
for path in [image_train, image_val, label_train, label_val]:
    os.makedirs(path, exist_ok=True)

# ======================================
# AMBIL SEMUA GAMBAR
# ======================================
images = [f for f in os.listdir(image_src)
          if f.lower().endswith((".jpg", ".jpeg", ".png"))]

random.seed(seed)
random.shuffle(images)

split_idx = int(len(images) * split_ratio)
train_images = images[:split_idx]
val_images = images[split_idx:]

# ======================================
# FUNGSI COPY DATA
# ======================================
def copy_data(img_list, img_dst, lbl_dst):
    for img in img_list:
        name = os.path.splitext(img)[0]

        img_path = os.path.join(image_src, img)
        lbl_path = os.path.join(label_src, name + ".txt")

        shutil.copy(img_path, os.path.join(img_dst, img))

        if os.path.exists(lbl_path):
            shutil.copy(lbl_path, os.path.join(lbl_dst, name + ".txt"))
        else:
            print(f"[WARNING] Label tidak ditemukan: {name}.txt")

# ======================================
# PROSES SPLIT
# ======================================
copy_data(train_images, image_train, label_train)
copy_data(val_images, image_val, label_val)

print("✅ SPLIT DATASET SELESAI")
print(f"Train images : {len(train_images)}")
print(f"Val images   : {len(val_images)}")
