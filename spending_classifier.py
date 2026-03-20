
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
def main():
    # 1) Veri
df = pd.DataFrame({
    "yas": [25, 32, 40, 28, 35, 45, 23, 50, 29, 38],
    "harcama": [5000, 3000, 8000, 4000, 7000, 9000, 2000, 10000, 4500, 8500]
})

# 2) Target oluştur
df["yuksek"] = (df["harcama"] > 6000).astype(int)

# 3) Feature / label
X = df[["yas"]]
y = df["yuksek"]

# 4) Train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5) Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression())
])

# 6) Eğitim
pipeline.fit(X_train, y_train)

# 7) Tahmin
y_pred = pipeline.predict(X_test)

print("Gerçek:", y_test.values)
print("Tahmin:", y_pred)

# 8) Başarı
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

# 9) Yeni örnek tahmini
yeni_veri = pd.DataFrame({"yas": [31, 47]})
yeni_tahmin = pipeline.predict(yeni_veri)
yeni_olasilik = pipeline.predict_proba(yeni_veri)

print("Yeni tahminler:", yeni_tahmin)
print("Yeni olasılıklar:", yeni_olasilik)


if __name__ == "main__":
    main()
# 1. Create dataset
    # 2. Create target
    # 3. Split data
    # 4. Build pipeline
    # 5. Train model
    # 6. Predict
    # 7. Evaluate
    # 8. New predictions
