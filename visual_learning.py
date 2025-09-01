import tensorflow as tf
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers, models, optimizers, utils, datasets

#tensorflow sequential

model = keras.Sequential(
    [
        layers.Input(shape = (28, 28, 1)),
        layers.Conv2D(32, (3,3), activation= 'relu'),
        layers.Conv2D(64, (3,3), activation = 'relu'),
        layers.MaxPooling2D(),
        layers.BatchNormalization(),

        layers.Conv2D(128, (3,3), activation= 'relu'),
        layers.MaxPooling2D(),
        layers.BatchNormalization(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation= 'softmax')

    ]
)

#functional approach : function that return a model
#keras.model : inherit from this class


def display_some_examples(examples , labels):
    plt.figure(figsize=(10,10))
    for i in range(25):
        idx = np.random.randint(0, examples.shape[0] - 1)
        img  = examples[idx]
        label = labels[idx]

        plt.subplot(5,5,(i+1))
        plt.title(str(label))
        plt.tight_layout()
        plt.imshow(img, cmap = 'gray')
    plt.show()


if __name__ == '__main__':
    (x_train, y_train),(x_test, y_test) = keras.datasets.mnist.load_data()
    print(x_test.shape)
    if False:
        display_some_examples(x_train, y_train)
    x_train = x_train.astype('float32') / 255
    x_test = x_test.astype('float32') / 255

    #add an additional dimension becuase the curent input is formated in (28,28), but we need (28,28,1) 
    # so we use axis = -1 which adds additional layer at the end
    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    num_classes = 10

    
    #y_train  = np.expand_dims(y_train , axis = -1)
    #y_test = np.expand_dims(y_test, axis =-1)

    y_train = utils.to_categorical(y_train, num_classes= num_classes)
    y_test = utils.to_categorical(y_test, num_classes= num_classes)

    model.compile(optimizer= 'adam', loss ='categorical_crossentropy', metrics=['accuracy'])
    
    #model training
    model.fit(x_train, y_train, batch_size=64, epochs=5, validation_split=0.2)

    # evaluation on test set
    model.evaluate(x_test, y_test, batch_size=64)
    