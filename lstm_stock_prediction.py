import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input

# 1. Download Dataset
data = yf.download(
    "GOOGL",
    start="2015-01-01",
    end="2025-01-01",
    auto_adjust=True
)

# 2. Select Closing Price
prices = data[['Close']].values

# 3. Train Test Split
split = int(len(prices) * 0.8)

train_data = prices[:split]

# 4. Normalize Data
scaler = MinMaxScaler(feature_range=(0, 1))

train_scaled = scaler.fit_transform(train_data)

# Transform test data using training scaler
all_scaled = scaler.transform(prices)

# 5. Create Training Sequences
X_train = []
y_train = []

for i in range(60, len(train_scaled)):
    X_train.append(train_scaled[i-60:i, 0])
    y_train.append(train_scaled[i, 0])

X_train = np.array(X_train)
y_train = np.array(y_train)

# 6. Create Testing Sequences
X_test = []
y_test = []

for i in range(split, len(all_scaled)):
    X_test.append(all_scaled[i-60:i, 0])
    y_test.append(all_scaled[i, 0])

X_test = np.array(X_test)
y_test = np.array(y_test)

# 7. Reshape Data
X_train = X_train.reshape(
    X_train.shape[0], 60, 1
)

X_test = X_test.reshape(
    X_test.shape[0], 60, 1
)

# 8. Build LSTM Model
model = Sequential([

    Input(shape=(60, 1)),

    LSTM(50, return_sequences=True),

    Dropout(0.2),

    LSTM(50, return_sequences=False),

    Dropout(0.2),

    Dense(25, activation='relu'),

    Dense(1)

])

# 9. Compile Model
model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

# 10. Train Model
model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.1

predictions = model.predict(X_test)

predictions = scaler.inverse_transform(predictions)

actual_prices = scaler.inverse_transform(
    y_test.reshape(-1, 1)
)

mse = mean_squared_error(
    actual_prices,
    predictions
)

mae = mean_absolute_error(
    actual_prices,
    predictions
)

print("Mean Squared Error:", mse)
print("Mean Absolute Error:", mae)

plt.figure(figsize=(12, 6))

plt.plot(
    actual_prices,
    label='Actual Price'
)

plt.plot(
    predictions,
    label='Predicted Price'
)

plt.title("LSTM Stock Price Prediction")

plt.xlabel("Days")
plt.ylabel("Stock Price (USD)")

plt.legend()
plt.show()


model.save("lstm_stock_model.keras")

print("LSTM Model Saved Successfully!")