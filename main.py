import numpy as np

from visualizing import *
from keras.layers import Conv2D
from keras.layers import MaxPooling2D , Dropout, Input
from keras.layers import Flatten
from keras.layers import Dense
from keras.models import Sequential
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# normalizing train and test data
X_train = training[:, 1:] / 255
y_train = training[:, 0]
X_test = test[:, 1:] / 255
y_test = test[:, 0]

# validating Train and test using train test split
X_train, X_valid, y_train, y_valid = train_test_split(X_train, y_train, test_size = 0.2, random_state = 12345)

# reshape to be [samples][pixels][height][width]
X_train = X_train.reshape(X_train.shape[0], 28, 28, 1).astype('float32')
X_valid = X_valid.reshape(X_valid.shape[0], 28, 28, 1).astype('float32')
X_test = X_test.reshape(X_test.shape[0], 28, 28, 1).astype('float32')

# function to create a model
def convolutional_model():
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), strides=(2, 2), activation='relu', input_shape=(28, 28, 1)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Flatten())
    model.add(Dense(32, activation='relu'))
    model.add(Dense(10, activation='sigmoid'))

    # compile model
    model.compile(optimizer=Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

model = convolutional_model()

# fit the model
model.fit(X_train, y_train, validation_data=(X_valid, y_valid), epochs=10, batch_size=32, verbose=1)

# evaluate the model
scores = model.evaluate(X_test, y_test, verbose=0)
print("Accuracy: {}\n Error: {}".format(scores[1], 100-scores[1]*100))

# predicted classes
def prediction_model():
    predict_classes = np.argmax(model.predict(X_test), axis=1)

    L = 5
    W = 5
    fig, axes = plt.subplots(L, W, figsize = (12, 12))
    axes = axes.ravel()

    for i in np.arange(0, L * W):
        axes[i].imshow(X_test[i].reshape(28, 28), cmap='gray')
        axes[i].set_title("Prediction Class  = {:0.1f}\n True Class = {:0.1f}".format(predict_classes[i], y_test[i]), fontsize=8)
        axes[i].axis('off')

    plt.subplots_adjust(wspace=0.5, hspace=0.5)
    plt.show()
    return predict_classes

predictions = prediction_model()

# Confusion metrics
cm = confusion_matrix(y_test, predictions)
plt.figure(figsize = (14, 10))
sns.heatmap(cm, annot=True, fmt="d")
plt.show()

# classification report
num_classes = 10
target_names = ["Class {}".format(i) for i in range( num_classes)]
print(classification_report(y_test, predictions, target_names=target_names))