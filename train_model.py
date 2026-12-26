# ==============================================================================
# 1. Import Libraries
# ==============================================================================
import argparse
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import time

from fd001 import FEATURES, read_cycles, training_windows

print("Libraries imported successfully.")

# ==============================================================================
# 2. Define Hyperparameters and Global Settings
# ==============================================================================
# Data processing parameters
batch_size = 256     

# Model architecture parameters
input_size = len(FEATURES)
hidden_dim = 128     
n_layers = 2         
output_size = 1      

# Training parameters
parser = argparse.ArgumentParser(description="Train the FD001 LSTM.")
parser.add_argument('--epochs', type=int, default=100)
num_epochs = parser.parse_args().epochs
if num_epochs < 1:
    parser.error('--epochs must be positive')
learning_rate = 0.001 

# ==============================================================================
# 3. Define the PyTorch LSTM Model
# ==============================================================================
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_dim, n_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.lstm = nn.LSTM(input_size, hidden_dim, n_layers, 
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.n_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.n_layers, x.size(0), self.hidden_dim).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

print("LSTM model definition complete.")


# ==============================================================================
# 4. Load and Preprocess Data (Robust Version)
# ==============================================================================
print("Loading and preprocessing data...")
start_time = time.time()

train_df = read_cycles('train_FD001.txt')
scaler = MinMaxScaler()
train_df[FEATURES] = scaler.fit_transform(train_df[FEATURES])
X_train, y_train = training_windows(train_df)

# Convert to PyTorch Tensors
X_train_tensor = torch.from_numpy(X_train).float()
y_train_tensor = torch.from_numpy(y_train).float()

# Create TensorDataset and DataLoader
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)

print(f"Data processing complete. Time elapsed: {time.time() - start_time:.2f}s")
print(f"Training data shape: {X_train_tensor.shape}")
print(f"Target data shape: {y_train_tensor.shape}")


# ==============================================================================
# 5. Initialize Model, Loss Function, and Optimizer
# ==============================================================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training will use device: {device}")

model = LSTMModel(input_size, hidden_dim, n_layers, output_size).to(device)
criterion = nn.MSELoss() 
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

print("Model, Loss Function, and Optimizer initialized.")

# ==============================================================================
# 6. Train the Model
# ==============================================================================
print("\nStarting model training...")
start_time = time.time()

for epoch in range(num_epochs):
    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        outputs = model(inputs)
        loss = criterion(outputs, labels.unsqueeze(1))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
    if (epoch+1) % 10 == 0 or epoch+1 == num_epochs:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

print(f"Model training complete. Total time: {time.time() - start_time:.2f}s")

# ==============================================================================
# 7. Save the Trained Model
# ==============================================================================
model_path = 'lstm_model.pth'
torch.save(model.state_dict(), model_path)
print(f"\nModel saved to: {model_path}")
