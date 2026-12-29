import torch.nn as nn
import torch
import numpy as np
from torchvision.datasets import MNIST
from pathlib import Path

# Define the dataset path and the structure of the neural network
DATASET_PATH = Path(__file__).parent.parent / 'data/mnist-dataset'
LAYERS = [(784, 512), (512, 256), (256, 10)]

# Load the MNIST dataset from the path, downloading it if it doesn't exist
# and creating a dataset from the training images
def load_mnist(dataset_path):
    training_dataset = MNIST(root=dataset_path, train=True, download=True)
    test_dataset = MNIST(root=dataset_path, train=False, download=True)
    return training_dataset, test_dataset
    
def save_data_to_file():
    training_dataset, test_dataset = load_mnist(DATASET_PATH)

    # Normalize images to the range [0, 1] in "float32" format
    # and reshape them to be 1D vector of size 784
    X_train = (training_dataset.data.numpy().astype(np.float32) / 255.0).reshape(-1, 784)
    X_test = (test_dataset.data.numpy().astype(np.float32) / 255.0).reshape(-1, 784)
    y_train = training_dataset.targets.numpy().astype(np.int64)
    y_test = test_dataset.targets.numpy().astype(np.int64)

    data_path = DATASET_PATH.parent / 'binaries'
    data_path.mkdir(parents=True, exist_ok=True)

    # Save data to binary files
    X_train.tofile(data_path / 'X_train.bin')
    X_test.tofile(data_path / 'X_test.bin')
    y_train.tofile(data_path / 'y_train.bin')
    y_test.tofile(data_path / 'y_test.bin')

def save_weights_to_file():
    # Set the seed for reproducibility
    torch.manual_seed(42)

    data_path = DATASET_PATH.parent / 'init_weights'
    data_path.mkdir(parents=True, exist_ok=True)

    # Save weights and biases to file
    for i, (n_in, n_out) in enumerate(LAYERS, start=1):
        layer = nn.Linear(n_in, n_out)
        layer.weight.detach().numpy().tofile(data_path / f'w{i}.bin')
        layer.bias.detach().numpy().tofile(data_path / f'b{i}.bin')

if __name__ == "__main__":
    save_data_to_file()
    save_weights_to_file()
    
    print(f"Data and weights saved successfully to {DATASET_PATH}")

