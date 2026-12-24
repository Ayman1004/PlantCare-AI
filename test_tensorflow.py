import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

print("TensorFlow :", tf.__version__)
print("NumPy :", np.__version__)
print("Pandas :", pd.__version__)

print("GPU disponible :",
      tf.config.list_physical_devices('GPU'))

print("Toutes les vérifications sont terminées !")