import re, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score

def clean(t):
    t = str(t).lower()
    t = re.sub(r"^.*?\(reuters\)\s*-?\s*", "", t)   # remove source leak
    t = re.sub(r"http\S+|[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# --- ISOT (label: 1 = real, 0 = fake) ---
fake = pd.read_csv("data/Fake.csv"); fake["label"] = 0
real = pd.read_csv("data/True.csv"); real["label"] = 1
df = pd.concat([fake, real]).sample(frac=1, random_state=42)
df["text_clean"] = (df["title"] + " " + df["text"]).map(clean)

# --- LIAR (for cross-dataset test) ---
cols = ["id","label","statement","subject","speaker","job","state","party",
        "c1","c2","c3","c4","c5","context"]
liar = pd.read_csv("data/train.tsv", sep="\t", header=None, names=cols)
fake_labels = {"pants-fire", "false", "barely-true"}
liar["y"] = liar["label"].apply(lambda x: 0 if x in fake_labels else 1)
liar["text_clean"] = liar["statement"].map(clean)

X_tr, X_te, y_tr, y_te = train_test_split(
    df["text_clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])

tfidf = TfidfVectorizer(stop_words="english", max_features=50000, ngram_range=(1, 2))
Xtr = tfidf.fit_transform(X_tr); Xte = tfidf.transform(X_te)
Xliar = tfidf.transform(liar["text_clean"])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Linear SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1),
}

rows = []
for name, m in models.items():
    m.fit(Xtr, y_tr)
    p = m.predict(Xte); pl = m.predict(Xliar)
    rows.append({"Model": name,
                 "ISOT Acc": accuracy_score(y_te, p),
                 "ISOT F1": f1_score(y_te, p),
                 "LIAR Acc (cross-dataset)": accuracy_score(liar["y"], pl),
                 "LIAR F1 (cross-dataset)": f1_score(liar["y"], pl)})
    print(name); print(classification_report(y_te, p))
    joblib.dump(m, f"models/{name.replace(' ', '_')}.pkl")

joblib.dump(tfidf, "models/tfidf.pkl")
results = pd.DataFrame(rows).round(4)
results.to_csv("results_baseline.csv", index=False)
print(results)