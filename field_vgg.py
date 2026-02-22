x = 0

while x <= 10:
    x+=1

    import tensorflow as tf
    from feasel_test.nn.tfcustom.layers import LinearPass
    from feasel_test.nn.tfcustom.callbacks22 import FeatureSelection
    import numpy as np
    import pandas as pd
    from tensorflow.keras.optimizers import Adam
    import os
    import json
    from sklearn.model_selection import train_test_split
    import sys
    import matplotlib.pyplot as plt
    import time
    import wandb
    from wandb.integration.keras import WandbCallback

    field2_table_path = '/home/itoliu/Desktop/feaselnet/multespectral-field-images/table_field2.csv'

    df2 = pd.read_csv(field2_table_path, usecols=["path", "tempC"])

    def process_labels(labels):
        for i in range(len(labels)):  # Correct the loop range
            if labels[i] >= 20:
                labels[i] = 2
            elif labels[i] <= 10:
                labels[i] = 0
            else:
                labels[i] = 1
        
        return labels

    bands = ("B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B11","B12","CLD")
    def load_json_image(json_path):
        """Loads image data from a JSON file and converts it into a Tensor."""
        with open(json_path, 'r') as f:
            img = json.loads(f.read())['data']
        
        mask = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
        img_array = np.array(img, dtype=np.float32) / 1e4  # Normalize if needed
        # img_array = img_array[:, :, mask]
        return img_array

    def eval_data_generator(file_paths):
        for file in file_paths:
            cube = load_json_image(file)
            yield cube

    def hsi_data_generator(file_paths, labels):
        for file, label in zip(file_paths, labels):
            cube = load_json_image(file)
            yield cube, label

    def get_data(data_paths, labels, augment=False, shape=(111, 113, 14), batch_size=32, shuffle_buffer_size=50, train_size=0.5, eval_size=0.2, val_size=0.2, test_size=0.1):
        output_signature = (
            tf.TensorSpec(shape=shape, dtype=tf.float32),
            tf.TensorSpec(shape=(3,), dtype=tf.float32)
        )
        
        labels = tf.one_hot(labels, depth=3).numpy()
        
        # split into train+val and test+eval
        data_paths_train_val, data_paths_test_eval, labels_train_val, labels_test_eval = train_test_split(
            data_paths, labels, test_size=eval_size+test_size, stratify=labels, random_state=42
        )
        
        # split train+val -> train and val
        data_paths_train, data_paths_val, labels_train, labels_val = train_test_split(
            data_paths_train_val, labels_train_val, test_size=val_size/(train_size+val_size), stratify=labels_train_val, random_state=42
        )
        
        # split test+eval -> test and eval
        data_paths_test, data_paths_eval, labels_test, labels_eval = train_test_split(
            data_paths_test_eval, labels_test_eval, test_size=eval_size/(eval_size+test_size), stratify=labels_test_eval, random_state=42
        )
        
        train_ds = tf.data.Dataset.from_generator(
            lambda: hsi_data_generator(data_paths_train, labels_train),
            output_signature=output_signature
        )
        
        train_ds = train_ds.shuffle(buffer_size=shuffle_buffer_size)
        train_ds = train_ds.batch(batch_size)
        train_ds = train_ds.repeat(-1)
        train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
        
        eval_ds = tf.data.Dataset.from_generator(
            lambda: eval_data_generator(data_paths_eval),
            output_signature=tf.TensorSpec(shape=shape, dtype=tf.float32)
        )
        eval_ds = eval_ds.batch(batch_size)
        eval_ds = eval_ds.prefetch(tf.data.AUTOTUNE)
        
        test_ds = tf.data.Dataset.from_generator(
            lambda: hsi_data_generator(data_paths_test, labels_test),
            output_signature=output_signature
        )
        test_ds = test_ds.batch(batch_size)
        test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
        
        val_ds = tf.data.Dataset.from_generator(
            lambda: hsi_data_generator(data_paths_val, labels_val),
            output_signature=output_signature
        )
        val_ds = val_ds.batch(batch_size)
        val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

        return train_ds, eval_ds, test_ds, val_ds, np.array(labels_eval), np.array(labels_test), np.array(labels_val), np.array(labels_train)

    paths_array = df2["path"].astype(str).to_numpy(dtype="str")  # Force string dtype
    paths_array = np.array([p + ".json" for p in paths_array])
    labels_array = df2["tempC"].to_numpy(dtype=np.float32)
    labels_array = process_labels(labels_array)
    print(len(paths_array))
    print(len(labels_array))

    train_ds, eval_ds, test_ds, val_ds, labels_eval, labels_test, labels_val, labels_train = get_data(paths_array, labels_array)
    print(len(labels_eval))
    print(labels_eval[2])

    def vgg_block(inputs, filters, l2, kernel_size= (3, 3)):
        out = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(l2))(inputs)
        out = tf.keras.layers.BatchNormalization()(out)
        out = tf.keras.layers.ReLU()(out)
        out = tf.keras.layers.Conv2D(filters, kernel_size, padding='same', kernel_regularizer=tf.keras.regularizers.l2(l2))(out)
        out = tf.keras.layers.BatchNormalization()(out)
        out = tf.keras.layers.ReLU()(out)
        out = tf.keras.layers.MaxPool2D(pool_size=(2, 2), strides=(2, 2))(out)
        return out


    def vgg_like(base_filters, n_blocks, dense_units, dropout_rate, input_shape=(111, 113, 14), n_classes=3, l2=0.002):
        assert n_blocks > 0, "Number of blocks has to be at least 1."
        
        inputs = x = tf.keras.Input(input_shape)
        x = LinearPass(name="Linear")(x)
        out = vgg_block(x, base_filters, l2=l2)
        for i in range(1, n_blocks):
            out = vgg_block(out, base_filters * 2 ** (i), l2=l2)
            
        out = tf.keras.layers.GlobalAveragePooling2D()(out)
        # out = tf.keras.layers.Flatten()(out)
        out = tf.keras.layers.Dense(dense_units, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2))(out)
        out = tf.keras.layers.Dropout(dropout_rate)(out)
        out = tf.keras.layers.Dense(dense_units//2, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2))(out)
        out = tf.keras.layers.Dropout(dropout_rate/2)(out)
        out = tf.keras.layers.Dense(dense_units//4, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2))(out)
        out = tf.keras.layers.Dropout(dropout_rate/4)(out)
        outputs = tf.keras.layers.Dense(n_classes, activation='softmax')(out)
        

        return tf.keras.Model(inputs=inputs, outputs=outputs, name="vgg_like")

    sweep_config = {
        'method': 'grid',  # or 'random', 'grid', 'bayes'
        'name': f'vgg_field_three{x}',
        'metric': {
            'name': 'val_accuracy',  # or any metric from model.fit
            'goal': 'maximize'  # or 'minimize'
        },
        'parameters': {
            'base_filters': {'values': [3]}, #3
            'n_blocks': {'values': [4]}, #3
            'dense_units': {'values': [128]}, #128
            'dropout_rate': {'values': [0.3]}, #0.3
            'l2': {'values': [0.002]} #0.002
        }
    }

    cb = FeatureSelection(evaluation_data=eval_ds,
                        layer_name="Linear",
                        n_classes=3,
                        samples=213,
                        evaluation_data_shape=(111, 113, 14),
                        evaluation_data_labels=labels_eval,
                        val_thresh=0.8,
                        callback={'eval_type': 'accuracy',
                                    'n_features': 3,
                                    'd_min': 10,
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
        wandb.init(name=f'vgg_field_three{x}', project="vgg_field", entity="shuaike-liu")
        config = wandb.config
        
        model = vgg_like(base_filters=3, n_blocks=config.n_blocks, dense_units=config.dense_units, dropout_rate=config.dropout_rate, l2=config.l2)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
        linear_layer = model.get_layer("Linear")
        batch_size = 32
        history = model.fit(train_ds,
                            epochs=200,
                            steps_per_epoch=len(paths_array)//batch_size,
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

    sweep_id = wandb.sweep(sweep_config, project="vgg_field", entity="shuaike-liu")
    wandb.agent(sweep_id=sweep_id, function=train)