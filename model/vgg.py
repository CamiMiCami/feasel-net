import tensorflow as tf
from ..feasel_test.nn.tfcustom.layers import LinearPass

def vgg_block(inputs, filters, kernel_size= (3, 3)):
    """
    Defines a VGG-style convolutional block consisting of two convolutional layers,
    batch normalization, activation, and max pooling.

    Parameters
    ----------
    inputs : tf.Tensor
        Input tensor to the VGG block.
    filters : int
        Number of filters for the convolutional layers.
    kernel_size : tuple, optional
        Size of the convolutional kernel. Default is (3, 3).

    Returns
    -------
    tf.Tensor
        Output tensor after applying the VGG block.
    """
    
    out = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.002))(inputs)
    out = tf.keras.layers.BatchNormalization()(out)
    out = tf.keras.layers.LeakyReLU()(out)
    out = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(0.002))(out)
    out = tf.keras.layers.BatchNormalization()(out)
    out = tf.keras.layers.LeakyReLU()(out)
    out = tf.keras.layers.MaxPool2D(pool_size=(2, 2), strides=(2, 2))(out)
    return out


def vgg_like(base_filters, n_blocks, dense_units, dropout_rate, input_shape=(480, 640, 100), n_classes=12):
    """
    Builds a VGG-like convolutional neural network.

    Parameters
    ----------
    base_filters : int
        Number of filters for the first convolutional block.
    n_blocks : int
        Number of VGG blocks in the network.
    dense_units : int
        Number of units in the dense layers.
    dropout_rate : float
        Dropout rate to reduce overfitting.
    input_shape : tuple, optional
        Shape of the input data. Default is (480, 640, 100).
    n_classes : int, optional
        Number of output classes. Default is 12.

    Returns
    -------
    tf.keras.Model
        A compiled VGG-like model.
    """
    
    assert n_blocks > 0, "Number of blocks has to be at least 1."
    
    inputs = x = tf.keras.Input(input_shape)
    x = LinearPass(name="Linear")(x)
    out = vgg_block(x, base_filters)
    for i in range(1, n_blocks):
        out = vgg_block(out, base_filters * 2 ** (i))
        
    out = tf.keras.layers.GlobalAveragePooling2D()(out)
    # out = tf.keras.layers.Flatten()(out)
    out = tf.keras.layers.Dense(dense_units, activation="leaky_relu", kernel_regularizer=tf.keras.regularizers.l2(0.002))(out)
    out = tf.keras.layers.Dropout(dropout_rate)(out)
    out = tf.keras.layers.Dense(dense_units/2, activation="leaky_relu", kernel_regularizer=tf.keras.regularizers.l2(0.002))(out)
    out = tf.keras.layers.Dropout(dropout_rate/2)(out)
    out = tf.keras.layers.Dense(dense_units/4, activation="leaky_relu", kernel_regularizer=tf.keras.regularizers.l2(0.002))(out)
    out = tf.keras.layers.Dropout(dropout_rate/4)(out)
    outputs = tf.keras.layers.Dense(n_classes, activation='softmax')(out)
    

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="vgg_like")