import os
import base64
import cv2
import numpy as np

from flask import (
    Flask,
    render_template,
    jsonify,
    send_from_directory
)

from flask_socketio import SocketIO, emit

import mediapipe as mp
import tensorflow as tf


# =====================================================
# FLASK
# Menjalankan web server + realtime communication
# =====================================================

app = Flask(__name__)
app.config['SECRET_KEY'] = 'sign-language-secret'

socketio = SocketIO(
    app,
    cors_allowed_origins="*"
)


# =====================================================
# LOAD MODELS
# memuat model AI yang sudah dilatih(otak AI).
# =====================================================

models = {
    "ALPHABET": tf.keras.models.load_model(
        "models/alphabet_model.h5"
    ),
    "NUMBERS": tf.keras.models.load_model(
        "models/numbers_model.h5"
    ),
    "WORDS": tf.keras.models.load_model(
        "models/words_model.h5"
    )
}

labels = {
    "ALPHABET": np.load(
        "models/alphabet_labels.npy",
        allow_pickle=True
    ),

    "NUMBERS": np.load(
        "models/numbers_labels.npy",
        allow_pickle=True
    ),

    "WORDS": np.load(
        "models/words_labels.npy",
        allow_pickle=True
    )
}


# =====================================================
# MEDIAPIPE
# deteksi tangan dari kamera secara real time ---> Mengubah gambar tangan menjadi landmark (titik koordinat)
# =====================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# =====================================================
# WORD SEQUENCE
# Mendukung deteksi gesture berbasis gerakan (bukan 1 frame)
# =====================================================

sequence = []
last_word_prediction = ""


# =====================================================
# DATASET PATHS
# Mengambil contoh data (gambar/video) untuk ditampilkan di web
# =====================================================

ALPHABET_PATH = "data/raw/alphabet/dataset_huruf/asl_alphabet_train"
DIGIT_PATH = "data/raw/digit/dataset_angka/Dataset"
WORDS_PATH = "data/raw/words/dataset_kata"


# =====================================================
# HELPER
# Ambil sample data dari folder
# =====================================================

def get_first_file(folder_path):

    if not os.path.exists(folder_path):
        return None

    files = sorted(os.listdir(folder_path))

    for file in files:

        if file.lower().endswith(
            (
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
                ".mp4",
                ".avi",
                ".mov"
            )
        ):
            return file

    return None


def build_guide_data(base_path, media_type):

    data = []

    if not os.path.exists(base_path):
        return data

    labels_list = sorted(os.listdir(base_path))

    for label in labels_list:

        label_path = os.path.join(
            base_path,
            label
        )

        if not os.path.isdir(label_path):
            continue

        sample_file = get_first_file(label_path)

        if sample_file:

            data.append({
                "label": label,
                "file": sample_file,
                "folder": label,
                "type": media_type
            })

    return data


# =====================================================
# ROUTES
# Menghubungkan URL dengan halaman HTML
# =====================================================

@app.route('/')
def home():
    return render_template(
        'home.html'
    )


@app.route('/detection')
def detection():
    return render_template(
        'detection.html'
    )


@app.route('/guide')
def guide():

    alphabet_data = build_guide_data(
        ALPHABET_PATH,
        "image"
    )

    digit_data = build_guide_data(
        DIGIT_PATH,
        "image"
    )

    words_data = build_guide_data(
        WORDS_PATH,
        "video"
    )

    return render_template(
        'guide.html',
        alphabet_data=alphabet_data,
        digit_data=digit_data,
        words_data=words_data
    )


@app.route('/about')
def about():
    return render_template(
        'about.html'
    )


# =====================================================
# DATASET FILE ACCESS
# Agar file dataset bisa diakses di web
# =====================================================

@app.route('/dataset/<path:filepath>')
def dataset_file(filepath):

    return send_from_directory(
        'data/raw',
        filepath
    )


# =====================================================
# SOCKET DETECTION
# Server menerima gambar dari client secara realtime
# =====================================================

@socketio.on('image')
def handle_image(data):

    global sequence
    global last_word_prediction

    mode = data['mode']

    try:

        img_data = base64.b64decode(
            data['image'].split(',')[1]
        )

        nparr = np.frombuffer(
            img_data,
            np.uint8
        )

        frame = cv2.imdecode(
            nparr,
            cv2.IMREAD_COLOR
        )

        frame = cv2.flip(
            frame,
            1
        )

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(
            rgb_frame
        )

        prediction = ""
        hand_count = 0

        if results.multi_hand_landmarks:

            hand_count = len(
                results.multi_hand_landmarks
            )

            primary_hand = (
                results.multi_hand_landmarks[0]
            )

            # =====================================
            # WORDS MODE
            # Deteksi gesture berbasis gerakan (time series)
            # =====================================

            if mode == "WORDS":

                coords = np.array([
                    [lm.x, lm.y, lm.z]
                    for lm in primary_hand.landmark
                ]).flatten()

                sequence.append(coords)

                if len(sequence) > 30:
                    sequence = sequence[-30:]

                if len(sequence) >= 20:

                    temp_sequence = sequence.copy()

                    while len(temp_sequence) < 30:
                        temp_sequence.append(
                            temp_sequence[-1]
                        )

                    result = models[
                        "WORDS"
                    ].predict(
                        np.expand_dims(
                            temp_sequence,
                            axis=0
                        ),
                        verbose=0
                    )[0]

                    confidence = float(
                        np.max(result)
                    )

                    label_index = int(
                        np.argmax(result)
                    )

                    if confidence > 0.60:

                        last_word_prediction = str(
                            labels["WORDS"][
                                label_index
                            ]
                        )

                prediction = (
                    last_word_prediction
                )

            # =====================================
            # ALPHABET & NUMBERS
            # Deteksi gesture statis (single frame)
            # =====================================

            else:

                points = []

                for lm in primary_hand.landmark:

                    points.extend(
                        [
                            lm.x,
                            lm.y
                        ]
                    )

                pred = models[
                    mode
                ].predict(
                    np.array([points]),
                    verbose=0
                )

                prediction = str(
                    labels[mode][
                        np.argmax(pred)
                    ]
                )

        else:

            sequence = []

            if mode == "WORDS":
                last_word_prediction = ""

        emit(
            'response',
            {
                'prediction': prediction,
                'hands_detected': hand_count,
                'status': hand_count > 0
            }
        )

    except Exception as e:

        print(
            f"Detection Error: {e}"
        )


# =====================================================
# MAIN
# Menjalankan server Flask
# =====================================================

if __name__ == '__main__':

    socketio.run(
        app,
        host='0.0.0.0',
        port=5000,
        debug=True
    )