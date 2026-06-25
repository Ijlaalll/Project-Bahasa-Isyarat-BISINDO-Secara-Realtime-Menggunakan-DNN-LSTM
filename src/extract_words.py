import cv2
import numpy as np
import os
import mediapipe as mp

# Konfigurasi
DATA_PATH = 'data/raw/words/dataset_kata/'
SAVE_PATH = 'data/processed/'
words = ["Baik", "Marah", "Sabar", "Sedih", "Senang"]
sequence_length = 30 # Kita ambil 30 frame per video

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)

sequences, labels = [], []

for idx, word in enumerate(words):
    word_path = os.path.join(DATA_PATH, word)
    videos = [f for f in os.listdir(word_path) if f.endswith(('.mp4', '.avi', '.mov'))]
    
    print(f"Memproses kata: {word} ({len(videos)} video)")
    
    for video_name in videos:
        cap = cv2.VideoCapture(os.path.join(word_path, video_name))
        window_frames = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)
            
            if results.multi_hand_landmarks:
                # Ambil koordinat x, y, z (21 titik * 3 = 63 fitur)
                res = np.array([[lm.x, lm.y, lm.z] for lm in results.multi_hand_landmarks[0].landmark]).flatten()
                window_frames.append(res)
        
        cap.release()
        
        # Sampling/Padding agar tepat 30 frame
        if len(window_frames) >= sequence_length:
            sequences.append(window_frames[:sequence_length])
            labels.append(idx)

# Simpan hasil
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

np.save(os.path.join(SAVE_PATH, 'words_X.npy'), np.array(sequences))
np.save(os.path.join(SAVE_PATH, 'words_y.npy'), np.array(labels))
print(f"Selesai! Total sekuens: {len(sequences)}")