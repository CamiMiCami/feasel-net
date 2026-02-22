x = 0

while x <= 5:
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
    import os
    import json
    from input_pipeline.handler_eval_seperate import get_hsi_dataset

    tf.keras.backend.clear_session()

    def load_hsi_path(folder, numbers=500):
        """
        Load valid (.dat, .json) HSI samples with labels: heart, kidney, liver.
        Each sample has one .dat file and one .json file with one label.
        """
        data_path_list = []
        label_list = []
        valid_labels = {"heart", "kidney", "liver"}
        count = 0

        for subdir in os.listdir(folder):
            subpath = os.path.join(folder, subdir)

            # Find the .dat file in the subdirectory
            dat_file = None
            for f in os.listdir(subpath):
                if f.endswith(".dat"):
                    dat_file = os.path.join(subpath, f)
                    break  # Assuming only one .dat per sample

            # Now find the annotation .json
            ann_dir = os.path.join(subpath, "annotations")
            if os.path.isdir(ann_dir):
                for f in os.listdir(ann_dir):
                    if f.endswith(".json"):
                        json_file = os.path.join(ann_dir, f)
                        with open(json_file, 'r') as jf:
                            data = json.load(jf)
                            if "label_meta" in data:
                                labels = list(data["label_meta"].keys())
                                if len(labels) == 1 and labels[0] in valid_labels:
                                    data_path_list.append(dat_file)
                                    label_list.append(labels[0])
                                    count += 1
                                    if count >= numbers:
                                        return data_path_list, label_list
                        break  # Only process one .json per sample

        return data_path_list, label_list



    folder1 = '/home/itoliu/Desktop/feaselnet/data/P087'
    folder2 = '/home/itoliu/Desktop/feaselnet/data/P088'

    data_paths1, label_list1 = load_hsi_path(folder1)
    # data_paths2, label_list2 = load_hsi_path(folder2)

    data_paths = data_paths1
    label_list = label_list1

    print(len(data_paths))
    print(len(label_list))

    unique_labels = set(label for labels in label_list for label in labels)
    print(unique_labels)

    train_ds, eval_ds, test_ds, val_ds, labels_eval, labels_test, labels_val, labels_train = get_hsi_dataset(data_paths, label_list, normalize=None) # ??????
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


    def vgg_like(base_filters, n_blocks, dense_units, dropout_rate, run, input_shape=(480, 640, 100), n_classes=3, l2=0.002):
        assert n_blocks > 0, "Number of blocks has to be at least 1."
        
        inputs = x = tf.keras.Input(input_shape)
        x = LinearPass(name="Linear")(x)
        out = vgg_block(x, base_filters, l2=l2)
        for i in range(1, n_blocks):
            out = vgg_block(out, base_filters * 2 ** (i), l2=l2)
            
        out = tf.keras.layers.GlobalAveragePooling2D()(out)
        out = tf.keras.layers.Dense(dense_units, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2))(out)
        out = tf.keras.layers.Dropout(dropout_rate)(out)
        #out = tf.keras.layers.Dense(int(dense_units/2), activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2))(out)
        #out = tf.keras.layers.Dropout(dropout_rate/2)(out)
        #out = tf.keras.layers.Dense(int(dense_units/4), activation="relu", kernel_regularizer=tf.keras.regularizers.l2(l2))(out)
        #out = tf.keras.layers.Dropout(dropout_rate/4)(out)
        outputs = tf.keras.layers.Dense(n_classes, activation='softmax')(out)
        

        return tf.keras.Model(inputs=inputs, outputs=outputs, name="vgg_like")

    sweep_config = {
        'method': 'grid',  # or 'random', 'grid', 'bayes'
        'name': f'vgg_liver_kidney_heart_no_feasel_{x}',
        'metric': {
            'name': 'val_accuracy',  # or any metric from model.fit
            'goal': 'maximize'  # or 'minimize'
        },
        'parameters': {
            'base_filters': {'values': [4]}, #3
            'n_blocks': {'values': [1]}, #3
            'dense_units': {'values': [16]}, #128
            'dropout_rate': {'values': [0.2]}, #0.3
            'l2': {'values': [0.002]}, #0.002
            'run': {'values': [1]}
        }
    }

    cb = FeatureSelection(evaluation_data=eval_ds,
                        layer_name="Linear",
                        n_classes=3,
                        samples=22,
                        evaluation_data_shape=(480, 640, 100),
                        evaluation_data_labels=labels_eval,
                        val_thresh=0.8,
                        callback={'eval_type': 'accuracy',
                                    'n_features': 3,
                                    'd_min': 20,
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
        wandb.init(name=f'vgg_liver_kidney_heart_no_feasel_{x}', project="vgg_3_labels", entity="shuaike-liu")
        config = wandb.config
        
        model = vgg_like(base_filters=3, n_blocks=config.n_blocks, run=config.run, dense_units=config.dense_units, dropout_rate=config.dropout_rate, l2=config.l2)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
        linear_layer = model.get_layer("Linear")
        batch_size = 16
        history = model.fit(train_ds,
                            epochs=250,
                            steps_per_epoch=len(data_paths)//batch_size,
                            shuffle=False,
                            validation_data=val_ds,
                            callbacks=[WandbCallback(save_graph=False, save_model=False)])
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

    sweep_id = wandb.sweep(sweep_config, project="vgg_3_labels", entity="shuaike-liu")
    wandb.agent(sweep_id=sweep_id, function=train)