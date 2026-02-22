x = 0

while x <= 25:
    x+=1

    import tensorflow as tf
    from feasel_test.nn.tfcustom.layers import LinearPass
    from feasel_test.nn.tfcustom.callbacks22 import FeatureSelection
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras.optimizers import Adam
    import matplotlib.pyplot as plt
    import time
    import wandb
    from wandb.integration.keras import WandbCallback
    from input_pipeline.handler_eval_seperate import get_hsi_dataset, load_hsi_path

    tf.keras.backend.clear_session()

    folder = '/home/itoliu/Desktop/feaselnet/data/P087'
    data_paths, label_list = load_hsi_path(folder)
    print(len(data_paths))
    train_ds, eval_ds, test_ds, val_ds, labels_eval, labels_test, labels_val, labels_train = get_hsi_dataset(data_paths, label_list, normalize=None)
    print(len(labels_eval))
    print(labels_eval[2])

    def residual_block(x, filters, kernel_size=3, strides=1, l2_strength=0.002):
        # Shortcut connection
        shortcut = x

        # First convolutional layer
        x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)

        # Second convolutional layer
        x = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
        x = tf.keras.layers.BatchNormalization()(x)

        if strides != 1 or x.shape[-1] != shortcut.shape[-1]:
            shortcut = tf.keras.layers.Conv2D(filters, 1, strides=strides, padding='valid', kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(shortcut)
            shortcut = tf.keras.layers.BatchNormalization()(shortcut)

        # Element-wise addition of shortcut and residual
        x = tf.keras.layers.Add()([x, shortcut])
        x = tf.keras.layers.ReLU()(x)

        return x


    def build_resnet(n_blocks, base_filters, dense_units, dropout_rate, input_shape=(480, 640, 100),  l2_strength=0.002):

        inputs = tf.keras.layers.Input(shape=input_shape)

        x = inputs
        
        x = LinearPass(name="Linear")(x)

        # Initial convolutional layer
        x = tf.keras.layers.Conv2D(base_filters, 3, padding='same', kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)

        # Residual blocks
        for i in range(1, n_blocks):
            if i % 2 == 0:
                x = residual_block(x, base_filters * 2 ** (i), l2_strength=l2_strength)
                x = tf.keras.layers.MaxPool2D((2, 2))(x)
            else:
                x = residual_block(x, base_filters * 2 ** (i), l2_strength=l2_strength)

        # Global Average pooling and final dense layer 
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        
        x = tf.keras.layers.Dense(dense_units, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
        x = tf.keras.layers.Dropout(dropout_rate)(x)
        x = tf.keras.layers.Dense(dense_units//2, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
        x = tf.keras.layers.Dropout(dropout_rate/2)(x)
        x = tf.keras.layers.Dense(dense_units//4, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2_strength))(x)
        x = tf.keras.layers.Dropout(dropout_rate/4)(x)
        
        outputs = tf.keras.layers.Dense(12, activation='softmax')(x)

        model = tf.keras.Model(inputs, outputs, name="res_net")
        return model

    sweep_config = {
        'method': 'grid',  # or 'random', 'grid', 'bayes'
        'name': f'resnet_feasel_{x}',
        'metric': {
            'name': 'val_accuracy',  # or any metric from model.fit
            'goal': 'maximize'  # or 'minimize'
        },
        'parameters': {
            'base_filters': {'values': [3]}, #3
            'n_blocks': {'values': [4]}, #4
            'dense_units': {'values': [128]}, #128
            'dropout_rate': {'values': [0.3]}, #0.3
            'l2': {'values': [0.002]} #0.002
        }
    }

    cb = FeatureSelection(evaluation_data=eval_ds,
                            layer_name="Linear",
                            n_classes=12,
                            samples=51,
                            evaluation_data_shape=(480, 640, 100),
                            evaluation_data_labels=labels_eval,
                            val_thresh=0.8,
                            callback={'eval_type': 'accuracy',
                                        'n_features': 3,
                                        'd_min': 10,
                                        'd_max': 200,
                                        'n_samples': None,
                                        'thresh': 0.8,
                                        'pruning_type': 'exp',
                                        'scale': True,
                                        'pruning_rate': 0.3,
                                        'remove_outliers': True,
                                        'accelerate': True})
    
    login_key = "ab949845f45ae9c941a360f5bd0b73298ce9eefc" # needs to be deleted

    def train():
        wandb.login(key=login_key)
        wandb.init(name=f'resnet_feasel_{x}', project="FeaSel-Net", entity="shuaike-liu")
        config = wandb.config
        
        model = build_resnet(base_filters=config.base_filters, n_blocks=config.n_blocks, dense_units=config.dense_units, dropout_rate=config.dropout_rate, l2_strength=config.l2)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
        linear_layer = model.get_layer("Linear")
        batch_size = 16
        history = model.fit(train_ds,
                            epochs=300,
                            steps_per_epoch=len(data_paths)//batch_size,
                            shuffle=False,
                            validation_data=val_ds,
                            callbacks=[WandbCallback(save_graph=False, save_model=False), cb])
        linear_pass_layer = None
        for layer in model.layers:
            if isinstance(layer, LinearPass):
                linear_pass_layer = layer
                print(layer)
                break
        if linear_pass_layer is not None:
            # Get the current weights
            current_weights = linear_pass_layer.get_weights()
            print("Current weights:", current_weights)
            print("Shape", current_weights[0].shape)

    sweep_id = wandb.sweep(sweep_config, project="FeaSel-Net", entity="shuaike-liu")
    wandb.agent(sweep_id=sweep_id, function=train)
