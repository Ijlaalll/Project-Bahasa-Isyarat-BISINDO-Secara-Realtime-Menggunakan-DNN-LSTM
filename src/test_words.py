import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model

# 1. Load Model dan Label
model = load_model('models/words_model.h5')
actions = np.load('models/words_labels.npy')

# 2. Setup MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.5)

# 3. Variabel Kontrol
sequence = []
sentence = []
threshold = 0.8  # Ambang batas keyakinan

def prob_viz(res, actions, input_frame):
    """ Fungsi untuk menampilkan grafik probabilitas di layar """
    output_frame = input_frame.copy()
    for num, prob in enumerate(res):
        # Membuat bar berwarna untuk setiap kata
        cv2.rectangle(output_frame, (0, 60+num*40), (int(prob*100), 90+num*40), (245, 117, 16), -1)
        cv2.putText(output_frame, f'{actions[num]}: {int(prob*100)}%', (0, 85+num*40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return output_frame

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    if results.multi_hand_landmarks:
        # Gunakan tangan pertama yang terdeteksi
        res_coords = np.array([[lm.x, lm.y, lm.z] for lm in results.multi_hand_landmarks[0].landmark]).flatten()
        sequence.append(res_coords)
        sequence = sequence[-30:] # Jaga 30 frame terakhir

        if len(sequence) == 30:
            res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
            
            # Visualisasi bar probabilitas
            frame = prob_viz(res, actions, frame)

            # Logika teks untuk kalimat di atas
            if res[np.argmax(res)] > threshold:
                word = actions[np.argmax(res)]
                if len(sentence) > 0:
                    if word != sentence[-1]:
                        sentence.append(word)
                else:
                    sentence.append(word)

        # Gambar skeleton tangan
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
    else:
        # Jika tangan hilang, kosongkan sequence agar tidak tercampur gerakan baru
        sequence = []

    # Tampilkan kalimat hasil deteksi di bagian atas
    cv2.rectangle(frame, (0,0), (640, 45), (45, 45, 45), -1)
    cv2.putText(frame, ' '.join(sentence[-5:]), (15, 35), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Uji Model Isyarat 5 Kata', frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()