import os
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import json

def read_hsi(file, normalize, mask=None):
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
        
    return cube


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


data_folder = '/home/itoliu/Desktop/feaselnet/data/P087'
normalize = 1  # normalization L1 norm

# Step 1: Load file paths and labels
paths, labels = load_hsi_path(data_folder, numbers=500)

# Step 2: Aggregate spectra per class
spectra_per_class = defaultdict(list)

for path, label in zip(paths, labels):
    cube = read_hsi(path, normalize=normalize)  # shape: (H, W, C)
    spectrum = cube.mean(axis=(0, 1))  # average spectrum over spatial dims
    spectra_per_class[label].append(spectrum)

# Step 3: Compute mean and std deviation spectrum for each organ class
mean_spectra = {
    label: np.mean(np.stack(spectra), axis=0)
    for label, spectra in spectra_per_class.items()
}
std_spectra = {
    label: np.std(np.stack(spectra), axis=0)
    for label, spectra in spectra_per_class.items()
}

# Step 4: Plotting mean ± std deviation
num_bands = mean_spectra["heart"].shape[0]
wavelengths = np.linspace(500, 1000, num_bands)  # Adjust if your wavelengths differ

plt.figure(figsize=(10, 5))
for label in mean_spectra.keys():
    mean_spec = mean_spectra[label]
    std_spec = std_spectra[label]
    plt.plot(wavelengths, mean_spec, label=label.capitalize())
    plt.fill_between(wavelengths,
                     mean_spec - std_spec,
                     mean_spec + std_spec,
                     alpha=0.3)

plt.xlabel("Wavelength (nm)")
plt.ylabel("Normalized Reflectance")
plt.title("Average Spectral Fingerprints of Organs ±1 Std Dev")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
