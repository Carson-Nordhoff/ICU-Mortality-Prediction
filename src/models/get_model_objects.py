from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from xgboost import XGBClassifier

from utils.logger import get_ml_system_logger
from utils.read_yaml import general_config

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV, GridSearchCV

from sklearn.pipeline import Pipeline

get_model_logger = get_ml_system_logger(__name__)

MODELS = ["logistic_regression", "random_forest", "xgboost"]

#add type hinting for return type?

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "avg_precision": "average_precision",
    "roc_auc": "roc_auc",
    "brier_score": "neg_brier_score",
}

CONFIG = general_config()
SEED = CONFIG["seed"]

def get_model(name: str, scale_pos_weight: float) -> LogisticRegression | RandomForestClassifier | xgb.XGBClassifier:

    match name:
        case "logistic_regression":
            return LogisticRegression(
                        class_weight='balanced',
                        random_state=SEED,
                        max_iter=CONFIG["models"]["logistic_regression"]["max_iter"]
                    )
        case "random_forest":
            return RandomForestClassifier(
                        class_weight='balanced',
                        random_state=SEED
                    )
        case "xgboost":
            return xgb.XGBClassifier(
                        scale_pos_weight = scale_pos_weight,
                        random_state=SEED
                    )
        case _:
            get_model_logger.critical(f"No model matches: {name}")
            raise ValueError(f"No model matches: {name}")

def get_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ])

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

def get_pipeline(model_name: str, scale_pos_weight: float, numeric_features: list[str], categorical_features: list[str]) -> Pipeline:

    return Pipeline(steps=[
        ('preprocessor', get_preprocessor(numeric_features, categorical_features)),
        (model_name, get_model(model_name, scale_pos_weight))
    ])

def get_hypertuner(tuner_name: str, clf: Pipeline, params, sgkf: StratifiedGroupKFold) -> GridSearchCV | RandomizedSearchCV:

    match tuner_name:
        case "grid_search":
            return GridSearchCV(
                estimator=clf,
                param_grid=params,
                cv=sgkf,
                scoring=scoring,
                refit="recall",
                error_score="raise"
            )
        case "randomized_search":
            return RandomizedSearchCV(
                estimator=clf,
                param_distributions=params,
                cv=sgkf,
                n_iter=CONFIG["randomized_search_cv"]["n_iter"],
                scoring=scoring,
                refit="recall",
                error_score="raise",
                random_state=SEED
            )

        case _:
            get_model_logger.critical(f"No hypertuner matches: {tuner_name}")
            raise ValueError(f"No hypertuner matches: {tuner_name}")