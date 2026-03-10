import numpy as np

inputs = np.array([0.05, 0.10])
b1 = 0.5
b2 = 0.7

np.random.seed(42)
w_hidden = np.random.uniform(-0.5, 0.5, (2, 2))
w_output = np.random.uniform(-0.5, 0.5, (2, 2))

def tanh(x):
    return np.tanh(x)

hidden_net = np.dot(inputs, w_hidden) + b1
hidden_out = tanh(hidden_net)

output_net = np.dot(hidden_out, w_output) + b2
final_output = tanh(output_net)

print("Weights Hidden:")
print(w_hidden)
print("\nWeights Output:")
print(w_output)
print("\nFinal Output:")
print(final_output)