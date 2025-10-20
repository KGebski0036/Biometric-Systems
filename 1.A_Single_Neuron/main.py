import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorflow import keras
from keras import layers
import matplotlib.pyplot as plt

model = keras.Sequential([
    keras.Input(shape=(1,)),
    layers.Dense(1),
])

x = tf.linspace(-1.0, 1.0, 100)
x = tf.reshape(x, (-1, 1))

y = model.predict(x)

plt.figure(dpi=100)
plt.plot(x, y, 'k')
plt.xlim(-1, 1)
plt.ylim(-1, 1)
plt.xlabel("Input: x")
plt.ylabel("Target: y")

w, b = model.weights
plt.title("Weight: {:0.2f}\nBias: {:0.2f}".format(w.numpy()[0][0], b.numpy()[0]))

plt.savefig("plot.png", dpi=150)
print("Plot saved as plot.png")