import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# 1. Load Data Angka
print("Memuat data angka...")
df = pd.read_csv('data/processed/numbers_data.csv')
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# 2. Preprocessing
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
classes = label_encoder.classes_
num_classes = len(classes)

print(f"Angka yang terdeteksi ({num_classes} kelas): {classes}")
y_categorical = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

# 3. Arsitektur Model (Disesuaikan untuk data angka yang lebih sedikit)
model = Sequential([
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. Training
print("Memulai training model angka...")
model.fit(X_train, y_train, epochs=40, batch_size=16, validation_data=(X_test, y_test))

# 5. Simpan Model & Label Angka
if not os.path.exists('models'): os.makedirs('models')
model.save('models/numbers_model.h5')
np.save('models/numbers_labels.npy', classes)

print("\nSukses! Model angka disimpan di models/")