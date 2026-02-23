# Importing standard libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense



def create_data_generators(train_path : str, test_path : str) -> tuple[tf.keras.preprocessing.image.DirectoryIterator, tf.keras.preprocessing.image.DirectoryIterator]:
    """
    Creates training and testing image data generators using directory-based datasets.

    This function applies data augmentation to the training dataset and only
    rescales pixel values for the test dataset. Images are resized to 64x64
    and loaded in batches for binary classification.

    Parameters
    ----------
    train_path : str
        Path to the training dataset directory. The directory must contain
        subfolders representing class labels.

    test_path : str
        Path to the test dataset directory. The directory must contain
        subfolders representing class labels.

    Returns
    -------
    tuple[DirectoryIterator, DirectoryIterator]
        A tuple containing:
        - training_set: rescaled training data iterator
        - test_set: rescaled test data iterator
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )

    test_datagen = ImageDataGenerator(rescale=1./255)

    training_set = train_datagen.flow_from_directory(
        train_path,
        target_size=(48, 48),
        color_mode="grayscale",
        batch_size=32,
        class_mode='categorical'
    )

    test_set = test_datagen.flow_from_directory(
        test_path,
        target_size=(48, 48),
        color_mode="grayscale",
        batch_size=32,
        class_mode='categorical'
    )

    return training_set, test_set


def build_cnn_model() -> Sequential:
    """
    Builds and compiles a Convolutional Neural Network (CNN) model
    for binary image classification.

    The architecture consists of:
    - Two convolutional layers with ReLU activation
    - Max pooling after each convolution
    - Flatten layer to convert feature maps to a 1D vector
    - Fully connected dense layer
    - Output layer with sigmoid activation for binary classification

    Returns
    -------
    Sequential
        A compiled Keras Sequential CNN model.
    """
    cnn = Sequential()

    cnn.add(Conv2D(filters=32, kernel_size=3, activation='relu', input_shape=[48, 48, 1]))
    cnn.add(MaxPooling2D(pool_size=2, strides=2))

    cnn.add(Conv2D(filters=64, kernel_size=3, activation='relu'))
    cnn.add(MaxPooling2D(pool_size=2, strides=2))

    cnn.add(Conv2D(filters=128, kernel_size=3, activation='relu'))
    cnn.add(MaxPooling2D(pool_size=2, strides=2))

    cnn.add(Conv2D(filters=256, kernel_size=3, activation='relu'))
    cnn.add(MaxPooling2D(pool_size=2, strides=2))

    cnn.add(Flatten())

    cnn.add(Dense(units=128, activation='relu'))
    cnn.add(Dense(units=7, activation='softmax'))

    cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    return cnn

def train_cnn_model(cnn: Sequential, training_set: tf.keras.preprocessing.image.DirectoryIterator, test_set: tf.keras.preprocessing.image.DirectoryIterator) -> None:
    """
    Trains the CNN model and saves it to disk.

    The model is trained for 50 epochs using the provided training
    and validation datasets. After training, the model is saved
    in Keras format.

    Parameters
    ----------
    cnn : Sequential
        The compiled CNN model to train.

    training_set : DirectoryIterator
        Training dataset iterator.

    test_set : DirectoryIterator
        Validation/test dataset iterator.

    Returns
    -------
    None
    """
    cnn.fit(x=training_set, validation_data=test_set, epochs=30)
    cnn.save('model.keras')



def main() -> None:
    """
    Main execution function.

    - Disables GPU usage.
    - Creates data generators.
    - Builds the CNN model.
    - Trains and saves the model.
    """
    tf.config.set_visible_devices([], 'GPU')    
    training_set, test_set = create_data_generators(train_path='archive/train', test_path='archive/test')
    cnn = build_cnn_model()
    train_cnn_model(cnn, training_set, test_set)


if __name__ == '__main__':
    main()