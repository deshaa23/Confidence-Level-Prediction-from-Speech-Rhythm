import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

INPUT_SHAPE = 40

model = Sequential([
    Dense(64, activation="relu", input_shape=(INPUT_SHAPE,)),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Dummy training data
X = np.random.rand(200, INPUT_SHAPE)
y = np.random.randint(0, 2, size=(200, 1))

model.fit(X, y, epochs=5, verbose=1)

model.save("model.h5")
print("✅ model.h5 created")
