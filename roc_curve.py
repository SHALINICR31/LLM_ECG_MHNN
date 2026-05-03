import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import TensorDataset, DataLoader

# import from your training script
from multi_modal_heart.tasks.train_risk_regression_model_with_recon_task import (
    get_model,
    LitSurvivalModel
)

# ----------------------------------
# Load original dataset
# ----------------------------------
x = np.load("ecg_data.npy")
y = np.load("y_labels.npy")

# ----------------------------------
# Recreate same test split
# seed=42, fold=0
# ----------------------------------
seed = 42
n_folds = 2
fold_num = 0

kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

for i, (train_idx, test_idx) in enumerate(kf.split(x, y[:, 0])):
    if i == fold_num:
        x_test = x[test_idx]
        y_test = y[test_idx]
        break

# ----------------------------------
# Build model
# ----------------------------------
encoder, decoder = get_model(
    model_name="ECG_attention",
    checkpoint_path="result/train_survival_net_dummy_0.5/ECG_attention_512/test/log/42/cval_1/checkpoints/epoch=268-val_c_index=0.55.ckpt",
    latent_code_dim=512
)

model = LitSurvivalModel(
    encoder=encoder,
    input_dim=512,
    decoder=decoder
)

# ----------------------------------
# Load trained model
# ----------------------------------
model_path = "result/train_survival_net_dummy_0.5/ECG_attention_512/test/42/cval_0/best_model_c_index_0.5189_lr_5.62341325190349e-07.pth"

model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

# ----------------------------------
# Predict scores
# ----------------------------------
test_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(x_test).float(),
        torch.from_numpy(y_test).float()
    ),
    batch_size=32,
    shuffle=False
)

scores = []
labels = []

with torch.no_grad():
    for xb, yb in test_loader:
        pred = model(xb)[0]

        scores.extend(pred[:, 0].cpu().numpy())   # HF risk score
        labels.extend(yb[:, 0].cpu().numpy())     # true HF labels

# ----------------------------------
# Compute ROC
# ----------------------------------
fpr, tpr, _ = roc_curve(labels, scores)
roc_auc = auc(fpr, tpr)

# ----------------------------------
# Plot ROC
# ----------------------------------
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], '--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve for HF Prediction")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

print("ROC AUC:", roc_auc)