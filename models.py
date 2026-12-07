import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# --- WEEK 5: LINEAR REGRESSION ---
class LinearRegressionScratch:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.epochs):
            y_pred = np.dot(X, self.weights) + self.bias
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

# --- WEEK 6: PERCEPTRON ---
class PerceptronScratch:
    def __init__(self, learning_rate=0.01, epochs=100):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.epochs):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = np.where(linear_output >= 0, 1, 0)
                
                update = self.lr * (y[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output >= 0, 1, 0)

# --- WEEK 7: MULTI-LAYER PERCEPTRON ---
class MLPScratch:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.001):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.b2 = np.zeros((1, output_size))
        self.lr = learning_rate

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = self.z2 # Linear output for regression
        return self.a2

    def backward(self, X, y, output):
        m = X.shape[0]
        dZ2 = output - y
        dW2 = (1/m) * np.dot(self.a1.T, dZ2)
        db2 = (1/m) * np.sum(dZ2, axis=0, keepdims=True)
        
        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.sigmoid_derivative(self.a1)
        dW1 = (1/m) * np.dot(X.T, dZ1)
        db1 = (1/m) * np.sum(dZ1, axis=0, keepdims=True)
        
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, epochs=500):
        for _ in range(epochs):
            output = self.forward(X)
            self.backward(X, y, output)

# --- WEEK 4: FORWARD CHAINING ALERT ---
def forward_chaining_alert(temp, load, fan):
    facts = set()
    if temp > 35: facts.add("TEMP_HIGH")
    if load > 80: facts.add("LOAD_HIGH")
    if fan < 30:  facts.add("FAN_LOW")
    
    if "TEMP_HIGH" in facts and "LOAD_HIGH" in facts:
        facts.add("ALERT_CRITICAL")
    if "TEMP_HIGH" in facts and "FAN_LOW" in facts:
        facts.add("ALERT_COOLING_FAILURE")
    if "ALERT_CRITICAL" in facts:
        facts.add("ACTION_MIGRATE")
    return facts

# --- GRADIENT CHECK ---
def gradient_check():
    print("--- Running Gradient Check ---")
    mlp = MLPScratch(input_size=2, hidden_size=3, output_size=1)
    X = np.random.randn(5, 2)
    y = np.random.randn(5, 1)
    
    output = mlp.forward(X)
    dZ2 = output - y
    dW2 = (1/X.shape[0]) * np.dot(mlp.a1.T, dZ2)
    analytical_grad = dW2[0, 0]
    
    epsilon = 1e-4
    original_weight = mlp.W2[0, 0]
    
    mlp.W2[0, 0] = original_weight + epsilon
    out_plus = mlp.forward(X)
    loss_plus = np.mean((out_plus - y)**2)
    
    mlp.W2[0, 0] = original_weight - epsilon
    out_minus = mlp.forward(X)
    loss_minus = np.mean((out_minus - y)**2)
    
    numerical_grad = (loss_plus - loss_minus) / (2 * epsilon)
    mlp.W2[0, 0] = original_weight
    
    print(f"Analytical Gradient: {analytical_grad:.8f}")
    print(f"Numerical Gradient:  {numerical_grad:.8f}")
    print(f"Difference: {abs(analytical_grad - numerical_grad):.8e} (Should be very small!)")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    gradient_check()
    
    print("\n--- Forward Chaining Alert ---")
    print(forward_chaining_alert(temp=38, load=90, fan=20))
    
    print("\n--- Loading Data & Training Models ---")
    df = pd.read_csv('telemetry_data.csv')
    X = df[['load', 'fan', 'current_temp']].values
    y = df['next_temp'].values.reshape(-1, 1)
    
    # Leak-Free Pipeline
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train)
    y_test_scaled = y_scaler.transform(y_test)
    
    # Train Linear Regression
    lr_model = LinearRegressionScratch(learning_rate=0.01, epochs=1000)
    lr_model.fit(X_train_scaled, y_train.flatten())
    lr_preds = lr_model.predict(X_test_scaled)
    lr_mse = np.mean((lr_preds - y_test.flatten())**2)
    
    # Train MLP
    mlp = MLPScratch(input_size=3, hidden_size=10, output_size=1, learning_rate=0.0001)
    mlp.train(X_train_scaled, y_train_scaled, epochs=500)
    
    mlp_preds_scaled = mlp.forward(X_test_scaled)
    mlp_preds = y_scaler.inverse_transform(mlp_preds_scaled)
    mlp_mse = np.mean((mlp_preds - y_test)**2)
    
    print(f"Linear Regression MSE: {lr_mse:.4f}")
    print(f"MLP MSE: {mlp_mse:.4f}")
    
    # Perceptron (Overheating Risk)
    y_train_class = (y_train.flatten() > 30.0).astype(int)
    y_test_class = (y_test.flatten() > 30.0).astype(int)
    
    perceptron = PerceptronScratch(learning_rate=0.01, epochs=50)
    perceptron.fit(X_train_scaled, y_train_class)
    preds_c = perceptron.predict(X_test_scaled)
    accuracy = np.mean(preds_c == y_test_class)
    print(f"Perceptron Accuracy (Is it overheating?): {accuracy * 100:.2f}%")
    
    # Plot Actual vs Predicted
    plt.figure(figsize=(10, 5))
    plt.plot(y_test[:50], label='Actual Temp', color='blue', marker='o')
    plt.plot(mlp_preds[:50], label='MLP Predicted Temp', color='red', linestyle='dashed')
    plt.title('Actual vs Predicted Temperatures (First 50 samples)')
    plt.xlabel('Sample')
    plt.ylabel('Temperature (°C)')
    plt.legend()
    plt.show()