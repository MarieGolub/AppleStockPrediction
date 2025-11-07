#Long Short Term Memory (LSTM) Recurrent Neural Network (RNN) for predicting stock prices
#import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#reads data from the csv file
all_apple_stock_data = pd.read_csv('C:/Users/marie/OneDrive/Documents/VSCode/Python/Apple Data.csv')
#displays the first 5 rows of the data
all_apple_stock_data.head()
apple_open_prices = all_apple_stock_data[['Open']].values

for price in apple_open_prices:
    #converts all prices in open column to floats and removes the dollar sign
    price[0] = price[0].replace('$', "")
    price[0] = float(price[0])

from sklearn.preprocessing import MinMaxScaler
#ensures that all prices in open colum are between 0 and 1, so that the prices do not vary too much
scaler = MinMaxScaler(feature_range=(0,1))
apple_prices_scaled = scaler.fit_transform(apple_open_prices)

num_of_prices = len(apple_prices_scaled)
apple_price_features = []
apple_price_labels = []
for i in range(10, (num_of_prices)):
    apple_price_features.append(apple_prices_scaled[i-10:i,0])
    apple_price_labels.append(apple_prices_scaled[i,0])

x_train = np.array(apple_price_features[0:100])
y_train = np.array(apple_price_labels[0:100])

x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

x_test = np.array(apple_price_features[101: ])
y_test = np.array(apple_price_labels[101: ])

import tensorflow as tf
import tensorflow as tf
LSTM = tf.keras.layers.LSTM
Dense = tf.keras.layers.Dense
Dropout = tf.keras.layers.Dropout
Input = tf.keras.layers.Input
Model = tf.keras.models.Model

input_layer = Input(shape = (x_train.shape[1],1))
lstm1 = LSTM(100,activation = "relu",return_sequences = True)(input_layer)#(first)input layer
drop1 = Dropout(0.1)(lstm1)
lstm2 = LSTM(120, activation = "relu", return_sequences = True)(drop1)#second layer
lstm3 = LSTM(80, activation = "relu", return_sequences = True)(lstm2)#third layer
lstm4 = LSTM(50,activation = "relu")(lstm3) #fourth layer
output_layer = Dense(1)(lstm4)
model = Model(input_layer, output_layer)
model.compile(optimizer = "adam", loss = "mse")

print(model.summary())

model_history = model.fit(x_train, y_train, batch_size = 20, epochs = 100, validation_data = (x_test,y_test), verbose = 1)

y_pred = model.predict(x_test)

y_pred = scaler.inverse_transform(y_pred)

y_test = y_test.reshape(-1,1)
y_test = scaler.inverse_transform(y_test)

plt.figure(figsize = (6,5))
plt.plot(y_test,color='red',label = "Historical Apple Stock Price")
plt.plot(y_pred, color = "green", label = "Predicted Apple Stock Price")

plt.title("Apple Stock Prices")
plt.xlabel("Date")
plt.ylabel("Stock Price")
plt.legend()
plt.show()

model.save(r"C:\Users\marie\OneDrive\Documents\VSCode\Python\TrainedAIModel1.keras")