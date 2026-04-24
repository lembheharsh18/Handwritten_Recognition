"""
cnn.py — Convolutional Neural Network using TensorFlow/Keras (Step 3)

Standard CNN architecture with configurable activation functions and optimizers.
Architecture: Conv2D → BN → MaxPool → Conv2D → BN → MaxPool → Flatten → Dense → Dropout → Dense
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def build_cnn(input_shape=(28, 28, 1), num_classes=13, activation='relu'):
    """
    Build a CNN model using TensorFlow/Keras.

    Args:
        input_shape: tuple, shape of input images
        num_classes: int, number of output classes
        activation: str, activation function for conv/dense layers

    Returns:
        Compiled Keras model
    """
    from tensorflow.keras import layers, models

    model = models.Sequential([
        # --- Block 1 ---
        layers.Conv2D(32, (3, 3), activation=activation, padding='same',
                      input_shape=input_shape, name='conv1'),
        layers.BatchNormalization(name='bn1'),
        layers.MaxPooling2D((2, 2), name='pool1'),

        # --- Block 2 ---
        layers.Conv2D(64, (3, 3), activation=activation, padding='same',
                      name='conv2'),
        layers.BatchNormalization(name='bn2'),
        layers.MaxPooling2D((2, 2), name='pool2'),

        # --- Block 3 ---
        layers.Conv2D(128, (3, 3), activation=activation, padding='same',
                      name='conv3'),
        layers.BatchNormalization(name='bn3'),

        # --- Classifier ---
        layers.Flatten(name='flatten'),
        layers.Dense(128, activation=activation, name='dense1'),
        layers.Dropout(0.5, name='dropout'),
        layers.Dense(num_classes, activation='softmax', name='output'),
    ])

    return model


def compile_cnn(model, optimizer='adam', lr=0.001):
    """
    Compile a CNN model with the specified optimizer.

    Args:
        model: Keras model
        optimizer: str, 'adam' or 'sgd'
        lr: float, learning rate

    Returns:
        Compiled model
    """
    from tensorflow.keras.optimizers import Adam, SGD

    if optimizer == 'adam':
        opt = Adam(learning_rate=lr)
    elif optimizer == 'sgd':
        opt = SGD(learning_rate=lr, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    model.compile(
        optimizer=opt,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def train_cnn(model, X_train, y_train, X_val, y_val, epochs=15, batch_size=128):
    """
    Train the CNN model.

    Args:
        model: compiled Keras model
        X_train, y_train: training data (2D images, one-hot labels)
        X_val, y_val: validation data
        epochs: int, number of epochs
        batch_size: int, batch size

    Returns:
        history: Keras History object (converted to dict)
    """
    keras_history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )

    # Convert to standard dict format matching MLP output
    history = {
        'train_loss': keras_history.history['loss'],
        'val_loss': keras_history.history['val_loss'],
        'val_accuracy': keras_history.history['val_accuracy'],
    }
    return history, model
