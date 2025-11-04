import pandas as pd
import numpy as np
import yfinance as yf
from arch import arch_model
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

print("Section 1: Fetching and Preparing Data...")

START_DATE = '2000-01-01'
END_DATE = '2023-12-31'

try:
    raw_data = yf.download(['^GSPC', '^VIX'], start=START_DATE, end=END_DATE)

    data = pd.DataFrame({
        'SP500': raw_data[('Close', '^GSPC')],
        'VIX': raw_data[('Close', '^VIX')]
    })

    data = data.ffill().dropna()

    if data.empty:
        raise ValueError("Data is empty after fetching and cleaning.")
    
    print(f"Successfully downloaded {len(data)} rows of data.")

except Exception as e:
    print(f"Data download failed: {e}")

print("Section 2: Feature Engineering...")

returns = np.log(data / data.shift(1)).dropna()

print("Fitting GARCH(1,1) model on SP500 returns...")
garch_model = arch_model(returns['SP500'] * 100, vol='Garch', p=1, q=1, dist='Normal')
garch_fit = garch_model.fit(disp='off')
garch_vol = garch_fit.conditional_volatility / 100

realized_vol = returns['SP500'].rolling(window=22).std()

data_features = pd.DataFrame({
    'SP500_ret': returns['SP500'],
    'VIX': returns['VIX'],
    'GARCH_vol': garch_vol,
    'Realized_vol': realized_vol
}, index=returns.index).dropna()

print("Section 3: Preparing Data for LSTM...")

features = data_features[['SP500_ret', 'VIX', 'GARCH_vol']]
target = data_features[['Realized_vol']]

scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()
X_scaled = scaler_x.fit_transform(features)
y_scaled = scaler_y.fit_transform(target)

LOOKBACK = 22
def create_sequences(X, y, lookback=LOOKBACK):
    X_seq, y_seq = [], []
    for i in range(len(X) - lookback):
        X_seq.append(X[i:(i + lookback)])
        y_seq.append(y[i + lookback])
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sequences(X_scaled, y_scaled, LOOKBACK)

split = int(len(X_seq) * 0.8)
X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

print("Section 4: Building Hybrid LSTM Model...")

model = Sequential([
    LSTM(128, activation='tanh', return_sequences=True, input_shape=(LOOKBACK, X_train.shape[2])),
    Dropout(0.1),
    LSTM(128, activation='tanh'),
    Dropout(0.1),
    Dense(1, activation='relu')
])

model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()

print("Section 5: Training Model...")

early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)
print("Section 6: Evaluation and Visualization...")

y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_real = scaler_y.inverse_transform(y_test)

plt.figure(figsize=(14,6))
plt.plot(y_real, label='Actual Volatility', color='blue', alpha=0.7)
plt.plot(y_pred, label='Hybrid LSTM Forecast', color='red', linestyle='--')
plt.title('Hybrid GARCH + LSTM Volatility Forecasting')
plt.xlabel('Time (Test Set)')
plt.ylabel('22-day Realized Volatility')
plt.legend()
plt.show()
