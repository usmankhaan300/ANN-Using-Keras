

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('Churn_Modelling.csv')

# Drop non-predictive columns
df.drop(columns=['RowNumber', 'CustomerId', 'Surname'], inplace=True)

# Convert categorical variables to dummy variables with 0s and 1s
df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True, dtype=int)

# Define features and target
X = df.drop(columns=['Exited'])
Y = df['Exited'].values.reshape(-1, 1)  # Reshape Y to (n_samples, 1) for consistency

# Split the data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=1)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()
model.add(Dense(64, input_dim=X_train_scaled.shape[1], activation='relu'))
model.add(Dense(1, activation='sigmoid'))  # 1 neuron for binary output
model.compile(loss='binary_crossentropy', optimizer='Adam')
history=model.fit(X_train_scaled, Y_train, epochs=10, validation_data=(X_test_scaled, Y_test))

y_log=model.predict(X_test_scaled)

y_pred=np.where(y_log>0.5,1,0)

from sklearn.metrics import accuracy_score
accuracy_score(Y_test, y_pred)

import matplotlib.pyplot as plt
plt.plot(history.history['loss'])