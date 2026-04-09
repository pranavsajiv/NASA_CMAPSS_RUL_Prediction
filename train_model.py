import pandas as pd
import numpy as np
import tensorflow as tf
import json
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit
import math

# ==========================================
# 1. LOAD & PREPARE TRAINING DATA
# ==========================================
cols = ['unit', 'cycle', 'os1', 'os2', 'os3'] + [f's{i}' for i in range(1, 22)]
df_train = pd.read_csv('CMAPS/train_FD001.txt', sep=r'\s+', header=None, names=cols)

def calculate_rul(df):
    max_cycles = df.groupby('unit')['cycle'].transform('max')
    df['RUL'] = max_cycles - df['cycle']
    # Clip RUL to simulate piecewise linear degradation
    df['RUL'] = df['RUL'].clip(upper=130)
    return df

df_train = calculate_rul(df_train)

features = ['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']

# Normalize entire dataframe (fit ONLY on training data)
min_vals = df_train[features].min()
max_vals = df_train[features].max()

df_train[features] = (df_train[features] - min_vals) / (max_vals - min_vals)

# Save scaling params for the Edge device
scaler_params = {'min': min_vals.tolist(), 'max': max_vals.tolist()}
with open('scaler_params.json', 'w') as f:
    json.dump(scaler_params, f)

# ==========================================
# 2. SLIDING WINDOW GENERATION (Temporal Context)
# ==========================================
sequence_length = 30 # Look back at the last 30 cycles

def create_sequences(df, features, seq_length):
    X_seq, y_seq, groups = [], [], []
    for unit_id in df['unit'].unique():
        unit_data = df[df['unit'] == unit_id]
        X_unit = unit_data[features].values
        y_unit = unit_data['RUL'].values
        
        # Slide a window of size 'seq_length' over the data
        for i in range(len(unit_data) - seq_length + 1):
            X_seq.append(X_unit[i:i+seq_length])
            y_seq.append(y_unit[i+seq_length-1])
            # Track the engine unit for proper validation splitting
            groups.append(unit_id) 
            
    return np.array(X_seq), np.array(y_seq), np.array(groups)

print("Formatting data into sliding windows...")
X_train_seq, y_train_seq, groups_seq = create_sequences(df_train, features, sequence_length)

# --- FIX 1: Proper Validation Split using GroupShuffleSplit ---
# This ensures data from the same engine doesn't bleed across train/val sets
gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
train_idx, val_idx = next(gss.split(X_train_seq, y_train_seq, groups=groups_seq))

X_train, X_val = X_train_seq[train_idx], X_train_seq[val_idx]
y_train, y_val = y_train_seq[train_idx], y_train_seq[val_idx]

print(f"Training shape: {X_train.shape}") 
print(f"Validation shape: {X_val.shape}") 

# ==========================================
# 3. BUILD 1D CNN MODEL
# ==========================================
model = tf.keras.Sequential([
    tf.keras.layers.Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(sequence_length, len(features))),
    tf.keras.layers.MaxPooling1D(pool_size=2),
    tf.keras.layers.Conv1D(filters=64, kernel_size=3, activation='relu'),
    tf.keras.layers.MaxPooling1D(pool_size=2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1) # RUL Output
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')

early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

print("\nTraining 1D CNN Model... ")
# Explicitly pass the validation data we split manually
history = model.fit(X_train, y_train, epochs=50, batch_size=64, validation_data=(X_val, y_val), callbacks=[early_stop], verbose=1)

# Then plot it
import matplotlib.pyplot as plt
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel('Epoch'); plt.ylabel('MSE Loss')
plt.legend(); plt.savefig('loss_curve.png')

# ==========================================
# 4. EVALUATE ON TEST DATA
# ==========================================
print("\n--- Evaluating Model on Test Data ---")
df_test = pd.read_csv('CMAPS/test_FD001.txt', sep=r'\s+', header=None, names=cols)
y_test_true = pd.read_csv('CMAPS/RUL_FD001.txt', sep=r'\s+', header=None, names=['RUL'])
y_test_true['RUL'] = y_test_true['RUL'].clip(upper=130)

# Normalize test data using TRAINING min/max
df_test[features] = (df_test[features] - min_vals) / (max_vals - min_vals)

X_test_seq = []
for unit_id in df_test['unit'].unique():
    unit_data = df_test[df_test['unit'] == unit_id]
    last_window = unit_data[features].values[-sequence_length:]
    
    # --- FIX 2: Handle Short Sequences ---
    # If the engine has fewer than 30 cycles, pad it by repeating the first recorded row ('edge' mode)
    if len(last_window) < sequence_length:
        pad_size = sequence_length - len(last_window)
        last_window = np.pad(last_window, ((pad_size, 0), (0, 0)), mode='edge')
        
    X_test_seq.append(last_window)

X_test_seq = np.array(X_test_seq)
y_pred = model.predict(X_test_seq).flatten()
y_true = y_test_true['RUL'].values

# --- FIX 3: Add Asymmetric CMAPSS Scoring Metric ---
def calculate_cmapss_score(y_true, y_pred):
    d = y_pred - y_true
    score = 0.0
    for error in d:
        if error < 0: # Underestimation (predicted < true)
            score += math.exp(-error / 13.0) - 1.0
        else:         # Overestimation (predicted >= true)
            score += math.exp(error / 10.0) - 1.0
    return score

rmse = math.sqrt(mean_squared_error(y_true, y_pred))
mae = mean_absolute_error(y_true, y_pred)
cmapss_score_val = calculate_cmapss_score(y_true, y_pred)

print(f"\nTEST RESULTS:")
print(f"Test RMSE:         {rmse:.2f} cycles")
print(f"Test MAE:          {mae:.2f} cycles")
print(f"Asymmetric Score:  {cmapss_score_val:.2f} (lower is better)")
print("---------------------------------------\n")

# ==========================================
# 5. CONVERT TO TINYML (INT8 QUANTIZATION)
# ==========================================
print("Quantizing and Converting to TFLite INT8...")

# --- FIX 4: Unbiased Representative Dataset ---
def representative_data_gen():
    # Randomly select 100 indices from the full training set to ensure a mix of healthy and failing states
    indices = np.random.choice(len(X_train), size=100, replace=False)
    for i in indices:
        yield [X_train[i:i+1].astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()

with open('turbofan_model_quantized.tflite', 'wb') as f:
    f.write(tflite_model)

print("SUCCESS!")
print("1. 'turbofan_model_quantized.tflite' created (Fully INT8 Quantized).")
print("2. 'scaler_params.json' created.")