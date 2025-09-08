import numpy as np
from sklearn.neural_network import MLPClassifier
import pickle

# Dummy data: 5 classes (A-E), 100 samples each, 64x64=4096 pixels
X = np.random.randint(0, 256, (500, 4096))
y = np.array([i for i in range(5) for _ in range(100)])

# Train model
model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=300)
model.fit(X, y)

# Save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save labels
labels = ['A', 'B', 'C', 'D', 'E']
with open("labels.txt", "w") as f:
    for label in labels:
        f.write(label + "\n")

print("✅ Dummy model.pkl and labels.txt generated.")
