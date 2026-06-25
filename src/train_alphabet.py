import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# 1. Load Data
df = pd.read_csv('data/processed/alphabet_data.csv')
X = df.iloc[:, :-1].values # Koordinat
y = df.iloc[:, -1].values  # Label

# 2. Encode Label (A-Z menjadi 0-25)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

# 3. Arsitektur Model (Responsif & Akurat)
model = Sequential([
    Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(y_categorical.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 4. Training
print("Memulai Training...")
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# 5. Simpan Model dan Label
model.save('models/alphabet_model.h5')
np.save('models/alphabet_labels.npy', label_encoder.classes_)
print("Model berhasil disimpan di folder models/")