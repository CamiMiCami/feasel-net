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