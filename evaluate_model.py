# ==============================================================================
# 1. Import Libraries
# ==============================================================================
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

from fd001 import FEATURES, evaluation_windows, read_cycles

# ==============================================================================
# 2. Define Model Architecture (Must be identical to training)
# ==============================================================================
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_dim, n_layers, output_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_dim, n_layers, 
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

print("Model architecture defined.")

# ==============================================================================
# 3. Load the Trained Model
# ==============================================================================
# Define model parameters (must be identical to training)
input_size = len(FEATURES)
hidden_dim = 128
n_layers = 2
output_size = 1

# Instantiate the model
device = torch.device('cpu') 
model = LSTMModel(input_size, hidden_dim, n_layers, output_size).to(device)

# Load the saved model weights
model_path = 'lstm_model.pth'
model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))

# Switch to evaluation mode (very important!)
model.eval()

print(f"Model loaded from {model_path} and set to evaluation mode.")

# ==============================================================================
# 4. Load and Process Test Data
# ==============================================================================
print("Loading and processing test data...")
# Load test data and ground truth RUL labels
test_df = read_cycles('test_FD001.txt')
truth_df = pd.read_csv('RUL_FD001.txt', sep=r'\s+', header=None)
if truth_df.shape[1] != 1 or truth_df.isna().any().any():
    raise ValueError('Expected one RUL value per line')
true_ruls = truth_df[0].to_numpy()

# --- CRITICAL: Use the same scaler fitted on the training data ---
# For simplicity, we re-load and fit the scaler on the training data here.
# In a production environment, the scaler object itself should be saved and loaded.
train_df = read_cycles('train_FD001.txt')
scaler = MinMaxScaler()
scaler.fit(train_df[FEATURES])

# Normalize the test data
test_df[FEATURES] = scaler.transform(test_df[FEATURES])

# --- Prepare input sequences for the test set (with padding) ---
X_test = torch.from_numpy(evaluation_windows(test_df, true_ruls))

print("Test data processing complete.")


# ==============================================================================
# 5. Make Predictions
# ==============================================================================
print("Making predictions on the test set...")
with torch.no_grad(): # No need to calculate gradients during evaluation
    y_pred = model(X_test.to(device))

predicted_ruls = y_pred.cpu().numpy().flatten()

# ==============================================================================
# 6. Evaluate and Visualize Results
# ==============================================================================
# Calculate Root Mean Squared Error (RMSE)
rmse = np.sqrt(np.mean((predicted_ruls - true_ruls)**2))
print(f"\nRoot Mean Squared Error (RMSE) on Test Set: {rmse:.2f}")

# Visualize the comparison
plt.figure(figsize=(14, 7))
engine_ids = np.arange(1, len(true_ruls) + 1)
plt.plot(engine_ids, true_ruls, label='True RUL', color='blue', marker='o', linestyle='None', markersize=6)
plt.plot(engine_ids, predicted_ruls, label='Predicted RUL', color='red', marker='x', linestyle='None', markersize=6)
plt.title('True vs. Predicted RUL on Test Set', fontsize=16)
plt.xlabel('Engine ID', fontsize=12)
plt.ylabel('Remaining Useful Life (RUL)', fontsize=12)
plt.legend()
plt.grid()
plt.show()
