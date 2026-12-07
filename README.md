LSTM Stock Price Prediction 📈

About Project

This project uses Long Short-Term Memory (LSTM), a type of Recurrent Neural Network (RNN), to predict stock prices using historical stock market data.

The model learns patterns from the previous 60 days of stock prices and predicts the next day's closing price.

Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- yfinance

Deep Learning Model

The project uses an LSTM-based neural network.

Model Architecture

- Input Layer (60, 1)
- LSTM (50 neurons)
- Dropout (0.2)
- LSTM (50 neurons)
- Dropout (0.2)
- Dense (25 neurons)
- Dense (1 neuron)

Dataset

- Source: Yahoo Finance
- Stock Symbol: GOOGL (Google)
- Data: Historical Closing Prices
- Time Period: 2015–2025
- Sequence Length: 60 Days

The dataset is downloaded automatically using the "yfinance" library.

Features

- Automatic stock data downloading
- Data preprocessing and normalization
- Time-series sequence creation
- LSTM model training
- Stock price prediction
- Actual vs Predicted price visualization
- Model evaluation using MSE and MAE
- Saving the trained model in ".keras" format

Installation

Install the required libraries:

pip install tensorflow numpy pandas matplotlib scikit-learn yfinance

Run Project

python lstm_stock_prediction.py

Output

The project displays:

- Model training results
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Actual vs Predicted Stock Price Graph

The trained model is saved as:

"lstm_stock_model.keras"

Learning Outcomes

- Understanding Long Short-Term Memory (LSTM)
- Understanding sequential data
- Learning time-series forecasting
- Building Deep Learning models using TensorFlow and Keras
- Understanding LSTM layers and Dropout
- Stock price prediction using LSTM

Disclaimer

This project is created for educational purposes only. Predictions are not financial advice and should not be used for actual trading decisions.

Author

Created as a Deep Learning practice project.