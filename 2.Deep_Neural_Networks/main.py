import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorflow import keras
from keras import layers
import matplotlib.pyplot as plt

#Change 'relu' to 'elu', 'selu', 'swish'
activation = "relu"
activation_layer = layers.Activation(activation)

x = tf.linspace(-3.0, 3.0, 100)
y = activation_layer(x)

plt.figure(dpi=100)
plt.plot(x, y)
plt.xlim(-3, 3)
plt.xlabel("Input")
plt.ylabel("Output")
plt.title(activation)
plt.savefig("plot.png", dpi=150)
print("Plot saved as plot.png")

# model = keras.Sequential([
#     layers.Dense(units=4, activation='relu', input_shape=[2]),
#     layers.Dense(units=3, activation='relu'),
#     layers.Dense(units=1),
# ])