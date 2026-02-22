import os
import json
import tensorflow as tf
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

from input_pipeline.augment import augmentation

# NEW
def load_hsi_path(folder, normalize=False, numbers=250):
    """
    Loads paths to hyperspectral imaging (HSI) .dat files and their corresponding annotation labels.

    Parameters:
    folder (str): Path to the main dataset directory.
    normalize (bool): Placeholder parameter, currently unused.
    numbers (int): Maximum number of HSI samples to load.

    Returns:
    tuple: A list of .dat file paths and a list of associated labels.
    """
    data_path_list = []
    label_list = []
    count = 0
    for subdir in os.listdir(folder):
        subpath = os.path.join(folder, subdir)
        for subsubdir in os.listdir(subpath):
            if subsubdir.endswith(".dat"):
                subsubpath1 = os.path.join(subpath, subsubdir)
                data_path_list.append(subsubpath1)
            elif subsubdir.endswith("annotations"):
                subsubpath2 = os.path.join(subpath, subsubdir)
                for subsubsubdir in os.listdir(subsubpath2):
                    if subsubsubdir.endswith(".json"):
                        subsubsubpath = os.path.join(subsubpath2, subsubsubdir)
                        with open(subsubsubpath, 'r') as file:
                            data = json.load(file)
                            if "label_meta" in data:
                                label_list.extend(data["label_meta"].keys())
                                count = count + 1
                                if count == numbers:
                                    return data_path_list, label_list 

# NEW
def read_hsi(file, normalize, mask, augment=False):
    """
    Reads a single hyperspectral imaging (HSI) .dat file and returns the data cube as a 3D numpy array.

    Parameters
    ----------
    file : str
        Path to the .dat file.
    normalize : int or None
        If specified, applies normalization using L-norm (e.g., 1 for L1 norm, 2 for L2 norm).
    mask : ndarray or None
        A boolean mask array specifying which spectral channels to keep. If None, all channels are kept.

    Returns
    -------
    cube : ndarray
        A 3D numpy array representing the HSI data cube (height, width, spectral channels).
    """
    shape = np.fromfile(file, dtype=">i", count=3)  # Read shape of HSI cube
    cube = np.fromfile(file, dtype=">f", offset=12)
    cube = cube.reshape(*shape)  # Reshape to data cube
    cube = np.flip(cube, axis=1)  # Flip y-axis to match RGB image coordinates

    cube = np.swapaxes(cube, 0, 1)  # Consistent image shape (height, width)
    cube = cube.astype(np.float32)  # Consistently convert to little-endian
        
    if mask is not None:
        cube = cube[:, :, mask]

    if normalize is not None:
        cube = cube / np.linalg.norm(cube, ord=normalize, axis=-1, keepdims=True)
        cube = np.nan_to_num(cube, copy=False)
 
    ### Augmentation part comment it out if not needed ###
    if augment == True:
        cube = tf.image.resize(cube, size=(480, 480)).numpy()
    ### Augmentation part comment it out if not needed ###
        
    return cube

# NEW
def eval_data_generator(file_paths, normalize, mask):
    """
    Generator function for loading hyperspectral imaging (HSI) data for evaluation.

    This function reads each .dat file from the provided file paths, applies optional normalization 
    and feature masking, and yields the processed data one at a time.

    Parameters
    ----------
    file_paths : list of str
        List of file paths to the HSI .dat files.
    normalize : int or None
        If specified, applies L-norm normalization (e.g., 1 for L1 norm, 2 for L2 norm).
    mask : ndarray or None
        Boolean mask specifying which spectral channels to keep. If None, all channels are retained.

    Yields
    ------
    cube : ndarray
        A 3D numpy array representing a single HSI data cube (height, width, spectral channels).
    """
    for file in file_paths:
        cube = read_hsi(file, normalize=normalize, mask=mask)
        yield cube

# NEW
def hsi_data_generator(file_paths, labels, normalize, mask):
    """
    Generator function for loading hyperspectral imaging (HSI) data along with corresponding labels.

    This function reads each .dat file from the provided file paths, applies optional normalization 
    and feature masking, and pairs each processed data cube with its corresponding label.

    Parameters
    ----------
    file_paths : list of str
        List of file paths to the HSI .dat files.
    labels : list
        List of labels corresponding to each file.
    normalize : int or None
        If specified, applies L-norm normalization (e.g., 1 for L1 norm, 2 for L2 norm).
    mask : ndarray or None
        Boolean mask specifying which spectral channels to keep. If None, all channels are retained.

    Yields
    ------
    tuple (cube, label)
        cube : ndarray
            A 3D numpy array representing a single HSI data cube (height, width, spectral channels).
        label : any
            The corresponding label for the data cube.
    """
    for file, label in zip(file_paths, labels):
        cube = read_hsi(file, normalize=normalize, mask=mask)
        yield cube, label

# NEW
def get_hsi_dataset(data_paths, labels, augment=False, shape=(480, 640, 100), mask=None, normalize=None, batch_size=16, shuffle_buffer_size=50, train_size=0.5, eval_size=0.2, val_size=0.2, test_size=0.1):
    """
    Creates and processes TensorFlow datasets for hyperspectral imaging (HSI) data.
    
    This function prepares datasets for training, validation, evaluation, and testing by:
    1. Encoding labels and applying one-hot encoding.
    2. Splitting the dataset into training, validation, evaluation, and test sets.
    3. Creating TensorFlow datasets using `tf.data.Dataset.from_generator()`.
    4. Applying augmentation, shuffling, batching, and prefetching for optimized data loading.

    Parameters
    ----------
    data_paths : list of str
        List of file paths to the HSI .dat files.
    labels : list of str
        List of corresponding class labels for each HSI data file.
    mask : ndarray or None, optional
        Boolean mask specifying which spectral channels to keep. If None, all channels are retained.
    normalize : int or None, optional
        If specified, applies L-norm normalization (e.g., 1 for L1 norm, 2 for L2 norm).
    batch_size : int, optional
        The number of samples per batch during training. Default is 16.
    shuffle_buffer_size : int, optional
        The buffer size for dataset shuffling. Default is 50.
    train_size : float, optional
        The proportion of the dataset to be used for training. Default is 0.5.
    eval_size : float, optional
        The proportion of the dataset to be used for evaluation. Default is 0.2.
    val_size : float, optional
        The proportion of the dataset to be used for validation. Default is 0.2.
    test_size : float, optional
        The proportion of the dataset to be used for testing. Default is 0.1.

    Returns
    -------
    train_ds : tf.data.Dataset
        The dataset for training.
    eval_ds : tf.data.Dataset
        The dataset for feature evaluation (used for feature selection).
    test_ds : tf.data.Dataset
        The dataset for testing the trained model.
    val_ds : tf.data.Dataset
        The dataset for validation during training.
    labels_eval : np.ndarray
        The labels corresponding to the evaluation dataset.
    labels_test : list
        The labels corresponding to the test dataset.
    labels_val : list
        The labels corresponding to the validation dataset.
    labels_train : list
        The labels corresponding to the training dataset.
    """
    
    # Define TensorFlow dataset output structure (expected shapes and data types)
    output_signature = (
        tf.TensorSpec(shape=shape, dtype=tf.float32), # (480, 640, 100)
        tf.TensorSpec(shape=(3,), dtype=tf.float32)
    )
    
    # Convert string labels to numerical labels
    label_encoder = LabelEncoder()
    integer_encoded = label_encoder.fit_transform(labels)
    unique_labels = np.unique(labels)

    print(unique_labels)
    print("Number Classes:", len(unique_labels))
    print(len(integer_encoded))
    print(len(data_paths))

    # Convert numerical labels to one-hot encoding
    num_classes = len(np.unique(integer_encoded))
    labels = to_categorical(integer_encoded, num_classes=num_classes)
    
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
        lambda: hsi_data_generator(data_paths_train, labels_train, normalize, mask=mask),
        output_signature=output_signature
    )
    
    ### Augmentation part comment it out if not needed ###
    if augment == True:
        train_ds = train_ds.map(lambda image, label: augmentation(image, label, apply_flip=True), num_parallel_calls=tf.data.AUTOTUNE)
    ### Augmentation part comment it out if not needed ###
    
    train_ds = train_ds.shuffle(buffer_size=shuffle_buffer_size)
    train_ds = train_ds.batch(batch_size)
    train_ds = train_ds.repeat(-1)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    
    eval_ds = tf.data.Dataset.from_generator(
        lambda: eval_data_generator(data_paths_eval, normalize, mask=mask),
        output_signature=tf.TensorSpec(shape=shape, dtype=tf.float32) # (480, 640, 100)
    )
    eval_ds = eval_ds.batch(batch_size)
    eval_ds = eval_ds.prefetch(tf.data.AUTOTUNE)
    
    test_ds = tf.data.Dataset.from_generator(
        lambda: hsi_data_generator(data_paths_test, labels_test, normalize, mask=mask),
        output_signature=output_signature
    )
    test_ds = test_ds.batch(batch_size)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    
    val_ds = tf.data.Dataset.from_generator(
        lambda: hsi_data_generator(data_paths_val, labels_val, normalize, mask=mask),
        output_signature=output_signature
    )
    val_ds = val_ds.batch(batch_size)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    return train_ds, eval_ds, test_ds, val_ds, np.array(labels_eval), labels_test, labels_val, labels_train

