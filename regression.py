# https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/refs/heads/master/insurance.csv

import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers 

insurance = pd.read_csv("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/refs/heads/master/insurance.csv")
insurance

insurance['sex']
insurance['smoker']
insurance['age']

insurance_one_hot =  pd.get_dummies(insurance)
insurance_one_hot.head()

# Create X and y values (features and labels)
X = insurance_one_hot.drop("charges",axis = 1)
y = insurance_one_hot["charges"]
X.head(), y.head()


# Create training and test sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)
len(X), len(X_train), len(X_test)

# Build a neural network (sort like model_2 before)
tf.random.set_seed(42)

insurance_model = keras.Sequential([
    keras.layers.Dense(10),
    keras.layers.Dense(1)

    ])


insurance_model.compile(loss=keras.losses.mae,
              optimizer=keras.optimizers.SGD(),
              metrics=["mae"])


insurance_model.fit(X_train, y_train, epochs=100)

# Check the results of the insurance model on the test data
insurance_model.evaluate(X_test, y_test)

y_train.median(), y_train.mean()

# Improve model

# part 1

tf.random.set_seed(42)

insurance_model_2 = keras.Sequential([
    keras.layers.Dense(100),
    keras.layers.Dense(10),
    keras.layers.Dense(1)
    ])


insurance_model_2.compile(loss=keras.losses.mae,
              optimizer=keras.optimizers.SGD(),
              metrics=["mae"])


insurance_model_2.fit(X_train, y_train, epochs=100)

# Check the results of the insurance model on the test data
insurance_model_2.evaluate(X_test, y_test)

# part 2

tf.random.set_seed(42)

insurance_model_3 = keras.Sequential([
    keras.layers.Dense(100),
    keras.layers.Dense(10),
    keras.layers.Dense(1)
    ])


insurance_model_3.compile(loss=keras.losses.mae,
              optimizer=keras.optimizers.Adam(),
              metrics=["mae"])


insurance_model_3.fit(X_train, y_train, epochs=100)

# Check the results of the insurance model on the test data
insurance_model_3.evaluate(X_test, y_test)

# part 3

tf.random.set_seed(42)

insurance_model_4 = keras.Sequential([
    keras.layers.Dense(100),
    keras.layers.Dense(10),
    keras.layers.Dense(1)
    ])


insurance_model_4.compile(loss=keras.losses.mae,
              optimizer=keras.optimizers.Adam(),
              metrics=["mae"])


history = insurance_model_4.fit(X_train, y_train, epochs=200)

# Check the results of the insurance model on the test data
insurance_model_4.evaluate(X_test, y_test)

pd.DataFrame(history.history).plot()
plt.ylabel("loss")
plt.xlabel("epochs")
plt.show()

# Preprocessing data (normalization and standardization)
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers 

insurance = pd.read_csv("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/refs/heads/master/insurance.csv")
insurance

insurance['smoker'], insurance['age']

from sklearn.compose import make_column_transformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

ct = make_column_transformer(
    (MinMaxScaler(), ["age","bmi","children"]),
    (OneHotEncoder(handle_unknown="ignore"),["sex","smoker","region"])
    )

X = insurance.drop("charges",axis = 1)
y = insurance["charges"]

# Create training and test sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

X_train

ct.fit(X_train)

X_train_normal = ct.transform(X_train)
X_test_normal = ct.transform(X_test)

X_train.loc[0]
X_train_normal[0]

X_train.shape, X_train_normal.shape

# Build a neural network (sort like model_2 before)
tf.random.set_seed(42)

insurance_model_5 = keras.Sequential([
    keras.layers.Dense(100),
    keras.layers.Dense(10),
    keras.layers.Dense(1)

    ])


insurance_model_5.compile(loss=keras.losses.mae,
              optimizer=keras.optimizers.Adam(),
              metrics=["mae"])


insurance_model_5.fit(X_train_normal, y_train, epochs=100)

insurance_model_5.evaluate(X_test_normal, y_test)

import joblib

# Save model
insurance_model_5.save("model.h5")

# Save column transformer
joblib.dump(ct, "column_transformer.pkl")
