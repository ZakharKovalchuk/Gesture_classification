import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras.models import Sequential
from keras.layers import Dropout, Dense, Conv2D, MaxPooling2D, Flatten

TRAIN_DIR = os.path.join("dataset", "train")
TEST_DIR = os.path.join("dataset", "test")
IMG_SIZE = (128, 128)


def process_data(dir, name):  # name param for naming .npy
    x_list = []
    y_list = []
    for folder in sorted(os.listdir(dir)):
        path = os.path.join(dir, folder)
        for file in sorted(os.listdir(path)):
            img_path = os.path.join(path, file)
            img = Image.open(img_path).convert("RGB")
            img = img.resize(IMG_SIZE)
            x_list.append(img)
            y_list.append(int(folder) - 1)  # to start from zero
    x = np.array(x_list)
    y = np.array(y_list)
    np.save(os.path.join("dataset", f"x_{name}.npy"), x)
    np.save(os.path.join("dataset", f"y_{name}.npy"), y)


# process_data(TRAIN_DIR, "train")
# process_data(TEST_DIR, "test")

x_train = np.load(os.path.join("dataset", "x_train.npy"))
x_test = np.load(os.path.join("dataset", "x_test.npy"))
y_train = np.load(os.path.join("dataset", "y_train.npy"))
y_test = np.load(os.path.join("dataset", "y_test.npy"))

'''
# testing
index = 3000
img = x_train[index]
plt.imshow(img)
plt.title(y_train[index] + 1)
plt.show()
'''
print(x_train.shape)
print(x_test.shape)

x_train = x_train.reshape(-1, 128, 128, 3)  # 3, because rgb
x_test = x_test.reshape(-1, 128, 128, 3)
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

print(x_train.shape)
print(x_test.shape)
num_categories = 5
y_train = keras.utils.to_categorical(y_train, num_categories)
y_test = keras.utils.to_categorical(y_test, num_categories)

model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)))
model.add(MaxPooling2D(2, 2))

model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(Dropout(0.2))

model.add(Conv2D(128, (3, 3), activation='relu'))
model.add(MaxPooling2D(2, 2))
model.add(Dropout(0.2))

model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(num_categories, activation='softmax'))
model.summary()
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy'])

history = model.fit(
    x_train, y_train, epochs=5, verbose=2, validation_data=(x_test, y_test)
)
model.save(os.path.join("models", "gesture_model_v2.h5"))


# --- PLOTTING RESULTS (ADDED SECTION) ---
def plot_training_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    # Plot 1: Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.xticks(epochs_range)

    # Plot 2: Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.xticks(epochs_range)

    plt.tight_layout()

    # Save the plot for your coursework
    plt.savefig('synthetic_training_results.png')
    print("Graph saved as 'synthetic_training_results.png'")

    # Show the plot
    plt.show()


# Execute plotting
plot_training_history(history)
