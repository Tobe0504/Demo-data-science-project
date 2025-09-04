from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from src.preprocessor_pipeline import build_preprocessor

def build_model_pipeline(num_features, cat_features):
    preprocessor = build_preprocessor(num_features, cat_features)
    model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    return pipeline
