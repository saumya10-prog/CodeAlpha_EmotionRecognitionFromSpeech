# CodeAlpha_EmotionRecognitionFromSpeech

import os
import librosa
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from tensorflow.keras.utils import to_categorical

from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Conv1D
from tensorflow.keras.layers import MaxPooling1D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import SimpleRNN
from tensorflow.keras.layers import Dropout

# ---------------------------------
# Dataset Path
# ---------------------------------

DATASET_PATH = "dataset"

# ---------------------------------
# Extract MFCC Features
# ---------------------------------

def extract_feature(file):

    audio, sr = librosa.load(file, sr=None)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    return np.mean(mfcc.T, axis=0)


# Load Dataset
X = []
Y = []

for emotion in os.listdir(DATASET_PATH):

    emotion_folder = os.path.join(DATASET_PATH, emotion)

    if not os.path.isdir(emotion_folder):
        continue

    for audio in os.listdir(emotion_folder):

        path = os.path.join(emotion_folder, audio)

        feature = extract_feature(path)

        X.append(feature)

        Y.append(emotion)

X = np.array(X)


# Encode Labels
encoder = LabelEncoder()

Y = encoder.fit_transform(Y)

Y = to_categorical(Y)


# Train Test Split
X_train, X_test, Y_train, Y_test = train_test_split(

    X,
    Y,
    test_size=0.2,
    random_state=42

)

# reshape
X_train = X_train.reshape(
    X_train.shape[0],
    X_train.shape[1],
    1
)

X_test = X_test.reshape(
    X_test.shape[0],
    X_test.shape[1],
    1
)

input_shape = X_train.shape[1:]
num_classes = Y.shape[1]


# CNN Model
cnn = Sequential()

cnn.add(
    Conv1D(
        64,
        3,
        activation='relu',
        input_shape=input_shape
    )
)

cnn.add(MaxPooling1D(2))

cnn.add(Flatten())

cnn.add(Dense(128, activation='relu'))

cnn.add(Dropout(0.4))

cnn.add(Dense(num_classes, activation='softmax'))

cnn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training CNN")

cnn.fit(
    X_train,
    Y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2
)


# Simple RNN
rnn = Sequential()

rnn.add(
    SimpleRNN(
        128,
        input_shape=input_shape
    )
)

rnn.add(Dense(64, activation='relu'))

rnn.add(Dense(num_classes, activation='softmax'))

rnn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training RNN")

rnn.fit(
    X_train,
    Y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2
)


# LSTM
lstm = Sequential()

lstm.add(
    LSTM(
        128,
        input_shape=input_shape
    )
)

lstm.add(Dense(64, activation='relu'))

lstm.add(Dropout(0.5))

lstm.add(Dense(num_classes, activation='softmax'))

lstm.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training LSTM")

history = lstm.fit(
    X_train,
    Y_train,
    epochs=30,
    batch_size=32,
    validation_split=0.2
)


# Evaluation
models = {

    "CNN":cnn,

    "RNN":rnn,

    "LSTM":lstm

}

for name, model in models.items():

    print()

    print(name)

    loss, accuracy = model.evaluate(
        X_test,
        Y_test
    )

    print("Accuracy:",accuracy)

    prediction = model.predict(X_test)

    prediction = np.argmax(prediction, axis=1)

    actual = np.argmax(Y_test, axis=1)

    print(classification_report(actual, prediction))

    print(confusion_matrix(actual, prediction))


# Save Best Model
lstm.save("speech_emotion_model.h5")

print("Model Saved")
