import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("result/train_survival_net_dummy_0.5/ECG_attention_512/test/mean_c_index_for_different_seeds.csv")

plt.figure(figsize=(8,5))
plt.bar(df["seed"].astype(str), df["mean_c_index"])

plt.xlabel("Seed")
plt.ylabel("Mean C-index")
plt.title("C-index Across Different Seeds")

plt.tight_layout()
plt.savefig("seed_cindex_graph.png")
plt.show()