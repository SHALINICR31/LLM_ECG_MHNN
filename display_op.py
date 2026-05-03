import pandas as pd

file_path = "result/train_survival_net_dummy_0.5/ECG_attention_512/test/mean_c_index_for_different_seeds.csv"

df = pd.read_csv(file_path)
print(df)