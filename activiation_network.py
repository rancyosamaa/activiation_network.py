import numpy as np

np.random.seed(42)

# Input values 
x = np.array([0.6, -0.1])

# Biases
b1 = 0.5
b2 = 0.7

# Random weights in range [-0.5, 0.5]
W1 = np.random.uniform(-0.5, 0.5, (2, 2))   
W2 = np.random.uniform(-0.5, 0.5, (2, 1))   

# tanh activation function
def tanh(x):
    return np.tanh(x)

# Forward propagation

# Hidden layer
z1 = np.dot(x, W1) + b1
a1 = tanh(z1)

# Output layer
z2 = np.dot(a1, W2) + b2
output = tanh(z2)

print("Weights Input-Hidden:\n", W1)
print("Weights Hidden-Output:\n", W2)
print("Network Output:\n", output)