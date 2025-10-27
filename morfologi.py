import cv2
import numpy as np 
import matplotlib.pyplot as plt

def tampilkan(judul, gambar):
    plt.imshow(gambar, cmap='gray')
    plt.title(judul)
    plt.axis('off')

def tambah_noise(img, jenis="salt_pepper", intensitas=0.02):
    """Menambahkan noise ke citra."""
    noisy = img.copy()
    if jenis == "salt_pepper":
        jumlah_noise = int(intensitas * img.size)
        for i in range(jumlah_noise):
            y = np.random.randint(0, img.shape[0])
            x = np.random.randint(0, img.shape[1])
            if np.random.rand() < 0.5:
                noisy[y, x] = 0       # pepper
            else:
                noisy[y, x] = 255     # salt
    elif jenis == "gaussian":
        noise = np.random.normal(0, 25, img.shape)  # mean=0, stddev=25
        noisy = img + noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy

def morfologi_citra(nama_file):
    # --- Baca gambar ---
    img = cv2.imread(nama_file, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Gambar {nama_file} tidak ditemukan!")
        return

    # --- Tambahkan noise ---
    noisy_img = tambah_noise(img, jenis="salt_pepper", intensitas=0.02)

    # --- Thresholding untuk ubah ke citra biner ---
    _, binary = cv2.threshold(noisy_img, 127, 255, cv2.THRESH_BINARY)

    # --- Buat kernel (struktur elemen) ---
    kernel = np.ones((5, 5), np.uint8)

    # --- Operasi morfologi ---
    erosi = cv2.erode(binary, kernel, iterations=1)
    dilasi = cv2.dilate(binary, kernel, iterations=1)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    gradient = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
    tophat = cv2.morphologyEx(binary, cv2.MORPH_TOPHAT, kernel)
    blackhat = cv2.morphologyEx(binary, cv2.MORPH_BLACKHAT, kernel)

    # --- Tampilkan hasil ---
    plt.figure(figsize=(13, 8))
    plt.subplot(2, 4, 1); tampilkan("Asli", img)
    plt.subplot(2, 4, 2); tampilkan("Dengan Noise", noisy_img)
    plt.subplot(2, 4, 3); tampilkan("Biner", binary)
    plt.subplot(2, 4, 4); tampilkan("Erosi", erosi)
    plt.subplot(2, 4, 5); tampilkan("Dilasi", dilasi)
    plt.subplot(2, 4, 6); tampilkan("Opening", opening)
    plt.subplot(2, 4, 7); tampilkan("Closing", closing)
    plt.subplot(2, 4, 8); tampilkan("Gradient", gradient)

    plt.tight_layout()
    plt.show()


# === MAIN PROGRAM ===
if __name__ == "__main__":
    print("=== Program Morfologi Citra ===")
    nama = input("Masukkan path gambar (misal: img/contoh.png): ")
    morfologi_citra(nama)
    print("=== Selesai ===")
    