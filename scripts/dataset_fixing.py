import pandas as pd
import numpy as np

fixed_length = 120  # Choose your window size
data = pd.read_csv("Dataset/breathing_dataset.csv")  # Make sure path is correct

for col in ['flow_window', 'thorax_window', 'spo2_window']:
    def fix_length(x):
        arr = np.array([float(i) for i in x.strip('[]').split()])  # handles space or dot separated
        if len(arr) < fixed_length:
            arr = np.pad(arr, (0, fixed_length - len(arr)))
        elif len(arr) > fixed_length:
            arr = arr[:fixed_length]
        return arr.tolist()
    
    data[col] = data[col].apply(fix_length)

data.to_csv("Dataset/breathing_dataset_fixed.csv", index=False)
print("Fixed dataset saved!")