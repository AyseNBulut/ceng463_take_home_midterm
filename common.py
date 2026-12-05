import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier

SEED = 42
DATA_PATH = "../data/adult_8000.csv"

NUMERIC_COLS = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL_COLS = ["workclass", "marital-status", "occupation", "relationship",
                    "race", "sex", "native-country"]
DROPPED_COLS = ["fnlwgt", "education"]  # see audit notebook for the reasons


def load_adult(path=DATA_PATH, drop_duplicates=True):
    """Load the 8000-row subsample, optionally drop exact duplicates, build binary target."""
    df = pd.read_csv(path)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    df["y"] = (df["class"] == ">50K").astype(int)
    return df.drop(columns=["class"] + DROPPED_COLS)


def split_data(df, seed=SEED):
    """Stratified 60/20/20 train/validation/test split. Done BEFORE any fitting."""
    X, y = df.drop(columns=["y"]), df["y"]
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor(scale=True, numeric_cols=None, categorical_cols=None):
    """Leakage-safe preprocessing. Every step is fitted on training data only."""
    numeric_cols = numeric_cols or NUMERIC_COLS
    categorical_cols = categorical_cols or CATEGORICAL_COLS
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_cols),
        ("cat", Pipeline(cat_steps), categorical_cols),
    ])

def make_nb_preprocessor(n_bins=5, numeric_cols=None, categorical_cols=None):
    """Representation for Bernoulli Naive Bayes: every feature becomes binary.
    Numeric features are cut into quantile bins (fitted on training data only)
    and one-hot encoded; categorical features are one-hot encoded."""
    numeric_cols = numeric_cols or NUMERIC_COLS
    categorical_cols = categorical_cols or CATEGORICAL_COLS
    num_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("bins", KBinsDiscretizer(n_bins=n_bins, encode="onehot-dense",
                                  strategy="quantile")),
    ]
    cat_steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric_cols),
        ("cat", Pipeline(cat_steps), categorical_cols),
    ])
def q2_pipelines():
    """Unfitted Q2 pipelines (same structure as in 05_q2_classifiers.ipynb), keyed by name."""
    return {
        "LogReg": Pipeline([("pre", make_preprocessor(scale=True)),
                            ("clf", LogisticRegression(max_iter=2000))]),
        "NaiveBayes": Pipeline([("pre", make_nb_preprocessor()),
                                ("clf", BernoulliNB())]),
        "NaiveBayes_Gaussian": Pipeline([("pre", make_preprocessor(scale=False)),
                                         ("clf", GaussianNB())]),
        "kNN": Pipeline([("pre", make_preprocessor(scale=True)),
                         ("clf", KNeighborsClassifier())]),
    }

def q4_pipelines():
    """Unfitted Q4 pipelines (same structure as in 06_q4_trees_ensembles.ipynb), keyed by name."""
    def tree_pipe(clf):
        return Pipeline([("pre", make_preprocessor(scale=False)), ("clf", clf)])
    return {
        "DecisionTree": tree_pipe(DecisionTreeClassifier(random_state=SEED)),
        "RandomForest": tree_pipe(RandomForestClassifier(random_state=SEED)),
        "AdaBoost": tree_pipe(AdaBoostClassifier(random_state=SEED)),
        "GradientBoosting": tree_pipe(GradientBoostingClassifier(random_state=SEED)),
    }


def build_candidates(names, results_dir="../results"):
    """Rebuild unfitted pipelines of the finalized candidates from the saved best parameters."""
    import json
    base = {**q2_pipelines(), **q4_pipelines()}
    params = {}
    for fname in ["q2_best_params.json", "q4_best_params.json"]:
        with open(f"{results_dir}/{fname}") as fh:
            params.update(json.load(fh))
    return {n: base[n].set_params(**params[n]) for n in names}