import os
import cv2
import mediapipe as mp
import pandas as pd

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

def extract_numbers_landmarks():
    data_list = []
    # SESUAIKAN PATH INI ke folder Dataset angka Anda
    full_path = 'data/raw/digit/dataset_angka/Dataset' 
    
    if not os.path.exists(full_path):
        print(f"Error: Folder {full_path} tidak ditemukan!")
        return

    # Loop setiap folder angka (0, 1, 2... 9)
    for label in sorted(os.listdir(full_path)):
        label_path = os.path.join(full_path, label)
        
        # Pastikan yang kita buka adalah folder, bukan file seperti README atau LICENSE
        if not os.path.isdir(label_path): 
            continue
        
        images = os.listdir(label_path)
        print(f"Memproses Angka: {label} ({len(images)} gambar)")
        
        for img_name in images:
            img = cv2.imread(os.path.join(label_path, img_name))
            if img is None: continue
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    res = []
                    # Ambil 21 titik koordinat x dan y (total 42 fitur)
                    for lm in hand_landmarks.landmark:
                        res.append(lm.x)
                        res.append(lm.y)
                    
                    res.append(label) # Label angka (0-9)
                    data_list.append(res)
    
    if data_list:
        # Simpan ke file CSV terpisah agar tidak bercampur dengan data huruf
        output_file = 'data/processed/numbers_data.csv'
        df = pd.DataFrame(data_list)
        df.to_csv(output_file, index=False)
        print(f"\nBerhasil! Data angka disimpan di: {output_file}")
        print(f"Total data: {len(df)} baris.")
    else:
        print("\nERROR: Tidak ada tangan yang terdeteksi!")

if __name__ == "__main__":
    extract_numbers_landmarks()