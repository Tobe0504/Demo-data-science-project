import joblib
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from src.data_split import load_data, split_data

MODEL_OUT = "outputs/models/xgb_pipeline.pkl"

df = load_data()
X_train, X_test, y_train, y_test = split_data(df)

pipeline = joblib.load(MODEL_OUT)
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:,1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_proba))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

explainer = shap.TreeExplainer(pipeline.named_steps["classifier"])
shap_values = explainer.shap_values(pipeline.named_steps["preprocessor"].transform(X_test))
shap.summary_plot(shap_values, features=pipeline.named_steps["preprocessor"].transform(X_test), feature_names=num_features+cat_features)
