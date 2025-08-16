import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


class MLP:
    def __init__(self, activation='sigmoid'):
        # Initialize weights and biases
        self.W1 = np.random.randn(2, 2)  # Input to hidden
        self.b1 = np.zeros((1, 2))
        self.W2 = np.random.randn(2, 1)  # Hidden to output
        self.b2 = np.zeros((1, 1))
        self.activation = activation

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def relu(self, x):
        return np.maximum(0, x)

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def forward(self, X):
        # Hidden layer
        self.z1 = np.dot(X, self.W1) + self.b1
        if self.activation == 'sigmoid':
            self.a1 = self.sigmoid(self.z1)
        else:  # ReLU
            self.a1 = self.relu(self.z1)

        # Output layer
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2

    def backward(self, X, y, output, learning_rate):
        # Output layer error
        error = output - y
        d_output = error * self.sigmoid_derivative(output)

        # Hidden layer error
        if self.activation == 'sigmoid':
            d_hidden = np.dot(d_output, self.W2.T) * self.sigmoid_derivative(self.a1)
        else:  # ReLU
            d_hidden = np.dot(d_output, self.W2.T) * self.relu_derivative(self.a1)

        # Update weights and biases
        self.W2 -= learning_rate * np.dot(self.a1.T, d_output)
        self.b2 -= learning_rate * np.sum(d_output, axis=0, keepdims=True)
        self.W1 -= learning_rate * np.dot(X.T, d_hidden)
        self.b1 -= learning_rate * np.sum(d_hidden, axis=0, keepdims=True)

    def train(self, X, y, learning_rate=0.1, iterations=1000):
        for i in range(iterations):
            output = self.forward(X)
            self.backward(X, y, output, learning_rate)

    def predict(self, X, threshold=0.5):
        return (self.forward(X) >= threshold).astype(int)

    def predict_proba(self, X):
        return self.forward(X)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def precision(y_true, y_pred):
    true_positives = np.sum((y_true == 1) & (y_pred == 1))
    predicted_positives = np.sum(y_pred == 1)
    return true_positives / (predicted_positives + 1e-7)  # Avoid division by zero


def recall(y_true, y_pred):
    true_positives = np.sum((y_true == 1) & (y_pred == 1))
    actual_positives = np.sum(y_true == 1)
    return true_positives / (actual_positives + 1e-7)


def f1_score(y_true, y_pred):
    prec = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)
    return 2 * (prec * rec) / (prec + rec + 1e-7)


def plot_roc(y_true, y_proba):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()
    return roc_auc


# XOR dataset
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# Hyperparameter tuning
learning_rates = [0.01, 0.1, 0.5]
iterations_list = [500, 1000, 5000]
activations = ['sigmoid', 'relu']

best_accuracy = 0
best_params = {}

for lr in learning_rates:
    for iters in iterations_list:
        for act in activations:
            # Train model
            model = MLP(activation=act)
            model.train(X, y, learning_rate=lr, iterations=iters)

            # Evaluate
            y_pred = model.predict(X)
            acc = accuracy(y, y_pred)

            # Track best model
            if acc > best_accuracy:
                best_accuracy = acc
                best_params = {
                    'learning_rate': lr,
                    'iterations': iters,
                    'activation': act,
                    'model': model
                }

            print(f"LR: {lr}, Iters: {iters}, Act: {act}, Acc: {acc:.4f}")

# Evaluate best model
print("\nBest Model:")
print(f"Learning Rate: {best_params['learning_rate']}")
print(f"Iterations: {best_params['iterations']}")
print(f"Activation: {best_params['activation']}")
print(f"Accuracy: {best_accuracy:.4f}")

best_model = best_params['model']
y_pred = best_model.predict(X)
y_proba = best_model.predict_proba(X)

# Calculate metrics
print("\nEvaluation Metrics:")
print(f"Precision: {precision(y, y_pred):.4f}")
print(f"Recall: {recall(y, y_pred):.4f}")
print(f"F1 Score: {f1_score(y, y_pred):.4f}")

# Plot ROC curve
print("\nROC Curve:")
roc_auc = plot_roc(y, y_proba)
print(f"AUC: {roc_auc:.4f}")