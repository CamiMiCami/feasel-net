import tensorflow as tf
from feasel_test.nn.tfcustom.layers import LinearPass


def residual_block(x, filters, kernel_size=3, strides=1, l2_strength=0.002):
    """
    Defines a residual block with two convolutional layers, batch normalization, and LeakyReLU activation.

    Parameters
    ----------
    x : tf.Tensor
        Input tensor to the residual block.
    filters : int
        Number of filters for the convolutional layers.
    kernel_size : int, optional
        Size of the convolutional kernel. Default is 3.
    strides : int, optional
        Stride size for convolution. Default is 1.
    l2_strength : float, optional
        L2 regularization strength for kernel regularization. Default is 0.002.

    Returns
    -------
    tf.Tensor
        Output tensor after applying the residual block.
    """
    
    # Shortcut connection
    shortcut = x

    # First convolutional layer
    x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU()(x)

    # Second convolutional layer
    x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
    x = tf.keras.layers.BatchNormalization()(x)

    if strides != 1 or x.shape[-1] != shortcut.shape[-1]:
        shortcut = tf.keras.layers.Conv2D(filters, 1, strides=strides, padding='valid', kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(shortcut)
        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    # Element-wise addition of shortcut and residual
    x = tf.keras.layers.Add()([x, shortcut])
    x = tf.keras.layers.LeakyReLU()(x)

    return x


def build_resnet(n_blocks, base_filters, dense_units, dropout_rate, input_shape=(480, 640, 100),  l2_strength=0.002):
    """
    Constructs a ResNet-like model using residual blocks and fully connected layers.

    Parameters
    ----------
    n_blocks : int
        Number of residual blocks in the model.
    base_filters : int
        Number of filters for the first convolutional layer.
    dense_units : int
        Number of units in the dense layers.
    dropout_rate : float
        Dropout rate to reduce overfitting.
    input_shape : tuple, optional
        Shape of the input data. Default is (480, 640, 100).
    l2_strength : float, optional
        L2 regularization strength for convolutional layers. Default is 0.002.

    Returns
    -------
    tf.keras.Model
        A compiled ResNet-like model.
    """

    inputs = tf.keras.layers.Input(shape=input_shape)

    x = inputs
    
    x = LinearPass(name="Linear")(x)

    # Initial convolutional layer
    x = tf.keras.layers.Conv2D(base_filters, 3, padding='same', kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU()(x)

    # Residual blocks
    for i in range(1, n_blocks):
        if i % 2 == 0:
            x = residual_block(x, base_filters * 2 ** (i), l2_strength=l2_strength)
            x = tf.keras.layers.MaxPool2D((2, 2))(x)
        else:
            x = residual_block(x, base_filters * 2 ** (i), l2_strength=l2_strength)

    # Global Average pooling and final dense layer 
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    x = tf.keras.layers.Dense(dense_units, activation="leaky_relu", kernel_regularizer=tf.keras.regularizers.l2(0.002))(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Dense(dense_units/2, activation="leaky_relu", kernel_regularizer=tf.keras.regularizers.l2(0.002))(x)
    x = tf.keras.layers.Dropout(dropout_rate/2)(x)
    x = tf.keras.layers.Dense(dense_units/4, activation="leaky_relu", kernel_regularizer=tf.keras.regularizers.l2(0.002))(x)
    x = tf.keras.layers.Dropout(dropout_rate/4)(x)
    
    outputs = tf.keras.layers.Dense(12, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs, name="res_net")
    
    return model