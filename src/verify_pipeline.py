import joblib, pandas as pd
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
from xgboost import plot_importance
import os
from src.config import OUTPUT_DIR


model = joblib.load("outputs/models/xgb_pipeline.pkl")

df = pd.read_csv("outputs/cleaned/processed/processed_master.csv")
X = df.drop(columns=["target_num"])
y = df["target_num"]
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")


preds = model.predict(X)
probs = model.predict_proba(X)[:, 1]


print(classification_report(y, preds))
print("ROC-AUC:", roc_auc_score(y, probs))
print("Confusion Matrix:\n", confusion_matrix(y, preds))


plot_importance(model.named_steps["classifier"]) 


plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"))