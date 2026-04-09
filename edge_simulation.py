import time
import json
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
import tensorflow as tf

# ==========================================
# CONFIGURATION
# ==========================================
THINGSBOARD_HOST = 'demo.thingsboard.io' # Change if using a local/custom instance
ACCESS_TOKEN = '7aXR6fjYbGc9WPNoTVHW'  # Paste your token from ThingsBoard
TEST_FILE = 'CMAPS/test_FD001.txt'
MODEL_PATH = 'turbofan_model_quantized.tflite'
SCALER_PATH = 'scaler_params.json'
DELAY_BETWEEN_READINGS = 0.2 # Seconds to wait between sending data

features = ['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21']
sequence_length = 30

# ==========================================
# INITIALIZATION
# ==========================================
print("Initializing Edge Simulator...")

# 1. Load Scaler
with open(SCALER_PATH, 'r') as f:
    scaler = json.load(f)
min_vals = np.array(scaler['min'])
max_vals = np.array(scaler['max'])

# 2. Load TFLite Model
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

# Get quantization parameters
input_scale, input_zero_point = input_details['quantization']
output_scale, output_zero_point = output_details['quantization']

# Debug: print quantization params to verify they look reasonable
print(f"Input  quantization -> scale: {input_scale:.6f}, zero_point: {input_zero_point}")
print(f"Output quantization -> scale: {output_scale:.6f}, zero_point: {output_zero_point}")

# 3. Connect to ThingsBoard via MQTT
client = mqtt.Client()
client.username_pw_set(ACCESS_TOKEN)
client.connect(THINGSBOARD_HOST, 1883, 60)
client.loop_start()

# 4. Load Data
cols = ['unit', 'cycle', 'os1', 'os2', 'os3'] + [f's{i}' for i in range(1, 22)]
df_test = pd.read_csv(TEST_FILE, sep=r'\s+', header=None, names=cols)

# ==========================================
# CONTINUOUS STREAMING LOOP
# ==========================================
print(f"Connected to ThingsBoard. Starting continuous simulation. Press Ctrl+C to stop...")

try:
    while True: # Infinite loop to keep the script running
        # Iterate through every unique engine in the dataset
        for unit_id in df_test['unit'].unique():
            print(f"\n--- Booting up Engine Unit #{unit_id} ---")
            engine_data = df_test[df_test['unit'] == unit_id]
            
            # CRITICAL: Reset the buffer for each new engine!
            buffer = [] 
            
            for index, row in engine_data.iterrows():
                # 1. Extract and normalize current reading
                current_reading = row[features].values
                normalized_reading = (current_reading - min_vals) / (max_vals - min_vals)
                
                # 2. Add to buffer
                buffer.append(normalized_reading)
                if len(buffer) > sequence_length:
                    buffer.pop(0) # Keep only the last 30 cycles
                    
                # 3. Predict if we have a full window
                if len(buffer) == sequence_length:
                    # Prepare input tensor
                    input_data = np.array([buffer], dtype=np.float32)
                    
                    # Quantize input to INT8
                    input_data_quantized = input_data / input_scale + input_zero_point
                    input_data_quantized = np.clip(input_data_quantized, -128, 127).astype(np.int8)
                    
                    # Run Inference
                    interpreter.set_tensor(input_details['index'], input_data_quantized)
                    interpreter.invoke()
                    
                    # Get Output and De-quantize back to float
                    # TFLite INT8 dequant formula: float = scale * (q - zero_point)
                    output_data_quantized = interpreter.get_tensor(output_details['index'])
                    raw_q = int(output_data_quantized[0][0])  # Cast to Python int to avoid int8 overflow
                    predicted_rul = output_scale * (raw_q - output_zero_point)
                    
                    # Clamp to valid RUL range [0, 130] — model was trained with RUL clipped at 130
                    predicted_rul = float(np.clip(predicted_rul, 0.0, 130.0))
                    
                    # 4. Construct Telemetry Payload
                    telemetry = {
                        "unit_id": int(unit_id),
                        "cycle": int(row['cycle']),
                        "predicted_RUL": float(predicted_rul)
                    }
                    
                    # Add raw sensor values to the dashboard payload
                    for i, f_name in enumerate(features):
                        telemetry[f_name] = float(current_reading[i])
                        
                    # 5. Publish to ThingsBoard
                    client.publish('v1/devices/me/telemetry', json.dumps(telemetry))
                    print(f"Engine: {unit_id} | Cycle: {row['cycle']} | Predicted RUL: {predicted_rul:.2f} | Sent to TB")
                
                else:
                    print(f"Engine: {unit_id} | Cycle: {row['cycle']} | Buffering... ({len(buffer)}/{sequence_length})")
                    
                # Delay to simulate real-time data streaming
                time.sleep(DELAY_BETWEEN_READINGS)

except KeyboardInterrupt:
    # This block catches the Ctrl+C command and exits gracefully
    print("\nSimulation terminated by user.")

finally:
    # Ensure the MQTT connection is closed cleanly no matter what
    client.loop_stop()
    client.disconnect()
    print("Disconnected from ThingsBoard.")