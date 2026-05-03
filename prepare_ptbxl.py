import pandas as pd
import numpy as np
import wfdb
import ast
import os
from scipy.stats import zscore

# Your exact path
DATA_PATH = r"C:\Users\crsha\Downloads\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3\ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

print("Loading CSV...")
df = pd.read_csv(os.path.join(DATA_PATH, "ptbxl_database.csv"), index_col="ecg_id")
df.scp_codes = df.scp_codes.apply(ast.literal_eval)

# Limit to 1000 samples
df = df[:1000]
print(f"Total records: {len(df)}")

# Load ECG signals
print("Loading ECG signals... (wait 2-3 minutes)")
X = []
for i, (idx, row) in enumerate(df.iterrows()):
    try:
        path = os.path.join(DATA_PATH, row["filename_lr"])
        signal, meta = wfdb.rdsamp(path)
        X.append(signal.T)  # [12, 1000]
    except Exception as e:
        print(f"  ⚠️ Skipping record {idx}: {e}")
        X.append(np.zeros((12, 1000)))
    if (i+1) % 100 == 0:
        print(f"  Loaded {i+1}/1000...")

X = np.array(X)  # [1000, 12, 1000]
X = X[:, :, :992] 
print(f"✅ ECG shape: {X.shape}")

# Normalize
X = zscore(X, axis=-1)
X = np.nan_to_num(X)

# Create labels
def has_hf(scp_codes):
    hf_codes = ["NORM", "HF", "LVH"]
    return int(any(k in scp_codes for k in hf_codes))

y = np.zeros((len(df), 6))
for i, (idx, row) in enumerate(df.iterrows()):
    hf = has_hf(row["scp_codes"])
    # Fake all 4 labels as same for demo
    y[i, 0] = hf    # HF status
    y[i, 1] = hf    # MI status (faked)
    y[i, 2] = hf    # AF status (faked)
    y[i, 3] = hf    # SCD status (faked)
    y[i, 4] = np.random.randint(1, 100)  # duration
    y[i, 5] = idx                    
print(f"✅ Labels shape: {y.shape}")
print(f"✅ Positive cases: {int(y[:,0].sum())}")

# Save
np.save("ecg_data.npy", X)
np.save("y_labels.npy", y)
print("✅ Saved ecg_data.npy and y_labels.npy")
print("✅ Ready to train!")