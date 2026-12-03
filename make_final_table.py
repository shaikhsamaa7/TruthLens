import pandas as pd
import matplotlib.pyplot as plt

res = pd.read_csv("results/results_baseline.csv")

bert = {"Model": "DistilBERT",
        "ISOT Acc": 0.9965, "ISOT F1": 0.9965,
        "LIAR Acc (cross-dataset)": 0.5416, "LIAR F1 (cross-dataset)": 0.5930}
res = pd.concat([res, pd.DataFrame([bert])], ignore_index=True).round(4)

cols = ["id","label","statement","subject","speaker","job","state","party",
        "c1","c2","c3","c4","c5","context"]
liar = pd.read_csv("data/train.tsv", sep="\t", header=None, names=cols)
fake_labels = {"pants-fire", "false", "barely-true"}
y = liar["label"].apply(lambda x: 0 if x in fake_labels else 1)
majority = max(y.mean(), 1 - y.mean())
print("LIAR 'always guess majority' accuracy:", round(majority, 4))

res.to_csv("results/final_results.csv", index=False)
print(res)

ax = res.plot(x="Model", y=["ISOT Acc", "LIAR Acc (cross-dataset)"],
              kind="bar", figsize=(10, 5))
ax.axhline(majority, color="red", linestyle="--",
           label=f"Always guess majority ({majority:.0%})")
ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.05); ax.legend()
plt.title("Same-dataset vs cross-dataset accuracy")
plt.xticks(rotation=20); plt.tight_layout()
plt.savefig("results/final_comparison.png", dpi=200)