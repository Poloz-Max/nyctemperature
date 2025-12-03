import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc
df = pd.read_csv(r"C:\Users\sveet\OneDrive\Desktop\nycdata\nyc_temperature.csv")
# Convert date to datetime
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%y")
df = df.sort_values("date").reset_index(drop=True)
num_cols = ["tmax", "tmin", "tavg", "departure", "HDD", "CDD",
            "precipitation", "new_snow", "snow_depth"]
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    df[col] = df[col].fillna(0)
df["tavg_prev"] = df["tavg"].shift(1)
df["delta"] = df["tavg"] - df["tavg_prev"]
df["target"] = (df["delta"] > 0).astype(int)
df = df.dropna()
features = num_cols
X = df[features]
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, shuffle=False
)
inhouse_model = GaussianNB()
inhouse_model.fit(X_train, y_train)
y_pred_inhouse = inhouse_model.predict(X_test)
y_prob_inhouse = inhouse_model.predict_proba(X_test)[:, 1]
acc_inhouse = accuracy_score(y_test, y_pred_inhouse)
print("In-house classifier accuracy:", round(acc_inhouse, 4))
oob_model = RandomForestClassifier(n_estimators=100, random_state=42)
oob_model.fit(X_train, y_train)
y_pred_oob = oob_model.predict(X_test)
y_prob_oob = oob_model.predict_proba(X_test)[:, 1]
acc_oob = accuracy_score(y_test, y_pred_oob)
print("Out-of-box classifier accuracy:", round(acc_oob, 4))
plt.figure(figsize=(7,5))
plt.scatter(df["tavg"], df["departure"], c=df["target"], cmap="bwr", alpha=0.6)
plt.xlabel("Average Temperature (tavg)")
plt.ylabel("Departure From Normal")
plt.title("Data Visualization: Temperature vs Departure")
plt.show()
df[features].hist(figsize=(10,8))
plt.suptitle("Feature Distributions")
plt.show()
fpr, tpr, _ = roc_curve(y_test, y_prob_inhouse)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f"In-house AUC = {roc_auc:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - In-house Classifier")
plt.legend()
plt.show()
fpr_oob, tpr_oob, _ = roc_curve(y_test, y_prob_oob)
roc_auc_oob = auc(fpr_oob, tpr_oob)
plt.figure(figsize=(7,5))
plt.plot(fpr_oob, tpr_oob, label=f"Out-of-box AUC = {roc_auc_oob:.3f}", color='green')
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Out-of-box Classifier")
plt.legend()
plt.show()
