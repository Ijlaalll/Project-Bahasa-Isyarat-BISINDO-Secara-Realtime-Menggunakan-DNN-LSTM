import os
import cv2
import mediapipe as mp
import pandas as pd

# Inisialisasi MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

def extract_landmarks():
    data_list = []
    # SESUAIKAN PATH INI
    full_path = 'data/raw/alphabet/dataset_huruf/asl_alphabet_train'
    
    if not os.path.exists(full_path):
        print(f"Error: Folder {full_path} tidak ditemukan!")
        return

    # Loop setiap folder label (A, B, C... del, nothing, space)
    for label in sorted(os.listdir(full_path)):
        label_path = os.path.join(full_path, label)
        if not os.path.isdir(label_path): continue
        
        # Ambil maksimal 300-500 gambar per kelas saja agar cepat dan tidak crash
        images = os.listdir(label_path)[:400] 
        print(f"Memproses Kelas: {label} ({len(images)} gambar)")
        
        for img_name in images:
            img = cv2.imread(os.path.join(label_path, img_name))
            if img is None: continue
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    res = []
                    # Ambil 21 titik koordinat x dan y
                    for lm in hand_landmarks.landmark:
                        res.append(lm.x)
                        res.append(lm.y)
                    
                    res.append(label)
                    data_list.append(res)
    
    if data_list:
        df = pd.DataFrame(data_list)
        df.to_csv('data/processed/alphabet_data.csv', index=False)
        print(f"\nBerhasil! Total data: {len(df)} baris.")
    else:
        print("\nERROR: Tidak ada tangan yang terdeteksi dari gambar!")

if __name__ == "__main__":
    extract_landmarks()