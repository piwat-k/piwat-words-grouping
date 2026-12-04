import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import ollama
from sklearn.decomposition import PCA

# กำหนดชื่อโมเดลและตั้งค่าฟอนต์ภาษาไทยสำหรับ Windows
MODEL_NAME = "embeddinggemma:latest"
plt.rcParams["font.family"] = "Tahoma"
plt.rcParams["axes.unicode_minus"] = False

# อ้างอิงพาธจากโฟลเดอร์หลักของโปรเจกต์ (piwat-k-j) รองรับทั้งตัวพิมพ์เล็ก/ใหญ่
BASE_DIR = Path(__file__).resolve().parent.parent
words_file = BASE_DIR / "Data" / "Words.txt"
if not words_file.exists():
    words_file = BASE_DIR / "data" / "words.txt"

output_dir = BASE_DIR / "Output"
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "word_map_result.png"

# ขั้นตอนที่ 1: อ่านรายการคำศัพท์จากไฟล์ Words.txt
with open(words_file, "r", encoding="utf-8") as f:
    words = [line.strip() for line in f if line.strip()]

if not words:
    raise ValueError(f"ไม่พบคำศัพท์ในไฟล์ {words_file} กรุณาเพิ่มคำลงไปก่อน")

print(f"โหลดคำศัพท์สำเร็จ จำนวน {len(words)} คำ")

# ขั้นตอนที่ 2: ส่งคำศัพท์ให้ Ollama แปลงเป็น Vector
print("กำลังแปลงข้อความเป็น Vector...")
vectors = []
for word in words:
    response = ollama.embeddings(model=MODEL_NAME, prompt=word)
    vectors.append(response["embedding"])

vectors = np.array(vectors)
print(f"ตัวอย่าง Vector 5 ตัวแรกของคำว่า '{words[0]}': {vectors[0][:5]}")
print(f"ขนาดมิติทั้งหมดของ Vector: {vectors.shape[1]} มิติ")

# ขั้นตอนที่ 3: ลดมิติข้อมูลให้เหลือ 2 มิติ (แกน X และ Y) ด้วยเทคนิค PCA
n_components = min(2, len(words), vectors.shape[1])
pca = PCA(n_components=n_components)
vectors_2d = pca.fit_transform(vectors)

# หากมีคำแค่คำเดียว ให้เติมแกน Y เป็น 0 เพื่อไม่ให้พัง
if vectors_2d.shape[1] == 1:
    vectors_2d = np.hstack([vectors_2d, np.zeros((vectors_2d.shape[0], 1))])

# ขั้นตอนที่ 4: วาดกราฟแสดงตำแหน่งของคำศัพท์
plt.figure(figsize=(10, 8))
for i, word in enumerate(words):
    x, y = vectors_2d[i, 0], vectors_2d[i, 1]
    plt.scatter(x, y, color="#1a73e8", s=100, alpha=0.8)
    plt.text(x + 0.015, y + 0.015, word, fontsize=12)

plt.title(f"แผนที่ความหมายของคำ ({MODEL_NAME})", fontsize=14)
plt.xlabel("แกนความหมายที่ 1 (Dimension 1)")
plt.ylabel("แกนความหมายที่ 2 (Dimension 2)")
plt.grid(True, linestyle="--", alpha=0.5)

# ขั้นตอนที่ 5: บันทึกรูปภาพผลลัพธ์ลงโฟลเดอร์ Output
plt.savefig(output_file, dpi=300, bbox_inches="tight")
print(f"บันทึกกราฟเรียบร้อยที่: {output_file}")
plt.show()