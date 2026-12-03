import os, re, joblib, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

os.makedirs("results", exist_ok=True)

def clean(t):
    t = str(t).lower()
    t = re.sub(r"^.*?\(reuters\)\s*-?\s*", "", t)
    t = re.sub(r"http\S+|[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

fake = pd.read_csv("data/Fake.csv"); fake["label"] = 0
real = pd.read_csv("data/True.csv"); real["label"] = 1
df = pd.concat([fake, real]).sample(frac=1, random_state=42)
df["text_clean"] = (df["title"] + " " + df["text"]).map(clean)

_, X_te, _, y_te = train_test_split(
    df["text_clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

tfidf = joblib.load("models/tfidf.pkl")
Xte = tfidf.transform(X_te)

names = ["Logistic Regression", "Naive Bayes", "Linear SVM", "Random Forest"]
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, n in zip(axes.flat, names):
    model = joblib.load(f"models/{n.replace(' ', '_')}.pkl")
    cm = confusion_matrix(y_te, model.predict(Xte))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Fake", "Real"], yticklabels=["Fake", "Real"])
    ax.set_title(n); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", dpi=200)

res = pd.read_csv("results/results_baseline.csv")
res.plot(x="Model", y=["ISOT Acc", "LIAR Acc (cross-dataset)"], kind="bar", figsize=(9, 5))
plt.ylabel("Accuracy"); plt.title("Same-dataset vs cross-dataset accuracy")
plt.xticks(rotation=20); plt.tight_layout()
plt.savefig("results/baseline_comparison.png", dpi=200)
print("Saved graphs in results/")