import numpy as np
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 1. Load Data
X = np.load('data/processed/words_X.npy')
y = np.load('data/processed/words_y.npy')
actions = np.array(["Baik", "Marah", "Sabar", "Sedih", "Senang"])

# 2. Preprocessing
y = to_categorical(y).astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

# 3. Model LSTM untuk 5 Kata
model = Sequential()
model.add(LSTM(64, return_sequences=True, activation='relu', input_shape=(30, 63)))
model.add(BatchNormalization())
model.add(Dropout(0.2))

model.add(LSTM(128, return_sequences=False, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.2))

model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

# 4. Callbacks (Agar training lebih cerdas)
early_stop = EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=0.0001)

# 5. Training
print(f"Memulai training dengan {X_train.shape[0]} data training...")
model.fit(
    X_train, y_train, 
    epochs=200, 
    batch_size=16, 
    validation_data=(X_test, y_test), 
    callbacks=[early_stop, reduce_lr]
)

# 6. Simpan Model
if not os.path.exists('models'):
    os.makedirs('models')

model.save('models/words_model.h5')
np.save('models/words_labels.npy', actions)

print("\n--- SELESAI ---")
print("Model baru (5 Kata) berhasil disimpan di folder models/.")