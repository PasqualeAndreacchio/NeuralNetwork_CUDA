from pathlib import Path
import numpy as np
import torch.nn as nn
import torch
import time

DATA_PATH = Path(__file__).parent.parent / "data"
EPOCHS = 30

# Helper function to load data
def load(path, dtype):
    return torch.from_numpy(np.fromfile(DATA_PATH / path, dtype=dtype))

# We measure the time using perf_counter(); however, if using CUDA, we need to make sure
# that GPU and CPU are working synchronously
def now():
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Define the NN architecture and load the weights
        layers = [nn.Linear(784, 512), nn.Linear(512, 256), nn.Linear(256, 10)] 
        self.layers = nn.ModuleList(layers)

        # Load the pre-generated weights into the layers
        with torch.no_grad():
          for i, layer in enumerate(layers, start=1):
            weights = load(f"init_weights/w{i}.bin", np.float32)
            layer.weight.copy_(weights.reshape(layer.weight.shape))
            layer.bias.copy_(load(f"init_weights/b{i}.bin", np.float32))
    
    def forward(self, x):
        for layer in self.layers[:2]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)   # logits
    
    def train_one_epoch(self, X_train, y_train, criterion, optimizer, batch_size=64):
        # To perform a fair time comparison, we leave the loss on the GPU (using device here
        # and .detach() in the loop) and we transfer it on the CPU only in the end, using .item()
        self.train()
        epoch_loss = torch.zeros((), device=X_train.device)

        # Training loop
        for inputs, labels in zip(X_train.split(batch_size), y_train.split(batch_size)):
            optimizer.zero_grad()
            # Forward pass + loss calculation + backprop
            loss = criterion(self(inputs), labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.detach() * len(labels)
        # Since there is a batch with 32 elements and loss.item() returns the avg loss
        # on the batch, we multiply times len(labels) to have the total loss over the batch
        # and we average it only in the end
        return epoch_loss.item() / len(X_train)
        
    def save_weights(self, path):
        path.mkdir(exist_ok=True, parents=True)

        for i, layer in enumerate(self.layers, start=1):
            layer.weight.detach().cpu().numpy().tofile(path / f"w{i}.bin")
            layer.bias.detach().cpu().numpy().tofile(path / f"b{i}.bin")
        
        print(f"All weights and biases saved successfully to {path}")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load the datasets
    X_train = load("binaries/X_train.bin", np.float32).reshape(-1, 784).to(device)
    X_test = load("binaries/X_test.bin", np.float32).reshape(-1, 784).to(device)
    y_train = load("binaries/y_train.bin", np.int64)
    y_test = load("binaries/y_test.bin", np.int64)  

    # Define NN, loss (cross-entropy) and "plain" SGD optimizer
    model = NeuralNetwork().to(device)
    criterion = nn.CrossEntropyLoss()  # it already includes softmax
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-03)

    total_time = 0.0
    # Training loop
    for i in range(EPOCHS):
        start = now()
        avg_loss = model.train_one_epoch(X_train, y_train, criterion, optimizer)
        elapsed = now() - start
        total_time += elapsed

        with torch.no_grad():
            accuracy = (model(X_test).argmax(1) == y_test).float().mean().item()
        
        # Show 1 in 5 epochs
        if (i+1) % 5 == 0:
            print(f"Epoch {i+1}/{EPOCHS}, average loss: {avg_loss}, accuracy: {accuracy}")

    # Save the final weights and biases to files
    model.save_weights(DATA_PATH / "final_weights")

    print(f"Total elapsed time for training: {total_time:.4f}s")