from pathlib import Path
import numpy as np
import pandas as pd
 
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
 
 
# -------------------------------------------------
# PATHS
# -------------------------------------------------
TRAIN_DIR = Path(r"TrainingData")
TEST_DIR = Path(r"TestingData")
 
 
# -------------------------------------------------
# HELPERS
# -------------------------------------------------
def safe_divide(a, b):
    b = b.replace(0, np.nan)
    return a / b
 
 
def make_probability_tier(prob):
    if prob >= 0.50:
        return "Strong 1st-round candidate"
    elif prob >= 0.15:
        return "Fringe / possible 1st-round candidate"
    else:
        return "Unlikely 1st-round candidate"
 
 
def build_pipeline(X):
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]
 
    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )
 
    model = LogisticRegression(
        max_iter=5000,
        class_weight="balanced",
        random_state=42,
    )
 
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", model),
        ]
    )
 
 
def evaluate_model(pipeline, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    preds = (probs >= 0.50).astype(int)
 
    return {
        "roc_auc": roc_auc_score(y, probs),
        "avg_precision": average_precision_score(y, probs),
        "accuracy_050": accuracy_score(y, preds),
    }
 
 
# -------------------------------------------------
# QB
# -------------------------------------------------
def add_qb_features(df):
    df = df.copy()
 
    df["total_games"] = df["regular_season_games"].fillna(0) + df["postseason_games"].fillna(0)
    df["total_wins"] = df["regular_season_wins"].fillna(0) + df["postseason_wins"].fillna(0)
    df["total_losses"] = df["regular_season_losses"].fillna(0) + df["postseason_losses"].fillna(0)
 
    df["made_playoffs"] = (df["postseason_games"].fillna(0) > 0).astype(int)
    df["passing_ypg"] = safe_divide(df["passing_yds"], df["total_games"])
    df["rushing_ypg"] = safe_divide(df["rushing_yds"], df["total_games"])
    df["pass_td_rate"] = safe_divide(df["passing_td"], df["passing_att"])
    df["int_rate"] = safe_divide(df["passing_int"], df["passing_att"])
    df["td_int_ratio"] = df["passing_td"] / df["passing_int"].replace(0, 0.5)
    df["win_pct"] = safe_divide(df["total_wins"], df["total_games"])
    df["efficiency_score"] = df["completion_pct"] * df["passing_ypa"]
    df["dual_threat_score"] = (
        df["rushing_ypg"].fillna(0)
        + (3 * safe_divide(df["rushing_td"], df["total_games"]).fillna(0))
    )
 
    major_confs = {"SEC", "ACC", "BIG TEN", "BIG 12", "PAC-12", "PAC-10", "PAC-2"}
    df["conf_grouped"] = (
        df["college_conference"]
        .astype(str)
        .str.upper()
        .apply(lambda x: x if x in major_confs else "OTHER")
    )
 
    combine_cols = ["forty", "bench", "vertical", "broad_jump", "cone", "shuttle"]
    for col in combine_cols:
        df[col + "_missing"] = df[col].isnull().astype(int)
 
    return df
 
 
def run_qb():
    train = pd.read_csv(TRAIN_DIR / "QB_train.csv")
    test = pd.read_csv(TEST_DIR / "QB_Test.csv")
 
    if "year" in train.columns:
        train = train[train["year"] > 2014].copy()
 
    train["first_round"] = (train["round"] == 1).astype(int)
 
    train = add_qb_features(train)
    test = add_qb_features(test)
 
    train = train.dropna(subset=["height", "weight"]).copy()
 
    combine_cols = ["forty", "bench", "vertical", "broad_jump", "cone", "shuttle"]
    for col in combine_cols:
        med = train[col].median()
        train[col] = train[col].fillna(med)
        test[col] = test[col].fillna(med)
 
    features = [
        "height",
        "weight",
        "completion_pct",
        "passing_ypa",
        "rushing_ypc",
        "conf_grouped",
        "made_playoffs",
        "passing_ypg",
        "td_int_ratio",
        "rushing_ypg",
        "win_pct",
        "efficiency_score",
        "dual_threat_score",
        "forty",
        "bench",
        "vertical",
        "broad_jump",
        "cone",
        "shuttle",
        "forty_missing",
        "bench_missing",
        "vertical_missing",
        "broad_jump_missing",
        "cone_missing",
        "shuttle_missing",
    ]
 
    X_train = train[features].copy()
    y_train = train["first_round"].copy()
    X_test = test[features].copy()
 
    pipeline = build_pipeline(X_train)
    metrics = evaluate_model(pipeline, X_train, y_train)
 
    pipeline.fit(X_train, y_train)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
 
    raw = test[["name", "college_team", "college_conference"]].copy()
    raw["prob_first_round"] = test_probs
    raw = raw.sort_values("prob_first_round", ascending=False).reset_index(drop=True)
    raw["raw_rank"] = raw.index + 1
    raw["probability_tier"] = raw["prob_first_round"].apply(make_probability_tier)
 
    return metrics, raw
 
 
# -------------------------------------------------
# WR
# -------------------------------------------------
def add_wr_features(df):
    df = df.copy()
 
    df["total_games"] = df["regular_season_games"].fillna(0) + df["postseason_games"].fillna(0)
    df["total_wins"] = df["regular_season_wins"].fillna(0) + df["postseason_wins"].fillna(0)
    df["total_losses"] = df["regular_season_losses"].fillna(0) + df["postseason_losses"].fillna(0)
 
    df["rec_per_game"] = safe_divide(df["receiving_rec"], df["total_games"])
    df["yds_per_game"] = safe_divide(df["receiving_yds"], df["total_games"])
    df["td_per_game"] = safe_divide(df["receiving_td"], df["total_games"])
    df["td_per_rec"] = safe_divide(df["receiving_td"], df["receiving_rec"])
    df["win_pct"] = safe_divide(df["total_wins"], df["total_wins"] + df["total_losses"])
    df["volume_x_efficiency"] = df["receiving_rec"] * df["receiving_ypr"]
 
    major_confs = {"SEC", "ACC", "BIG TEN", "BIG 12", "PAC-12", "PAC-10", "PAC-2"}
    df["conf_grouped"] = (
        df["college_conference"]
        .astype(str)
        .str.upper()
        .apply(lambda x: x if x in major_confs else "OTHER")
    )
 
    combine_cols = ["forty", "bench", "vertical", "broad_jump", "cone", "shuttle"]
    for col in combine_cols:
        df[col + "_missing"] = df[col].isnull().astype(int)
 
    return df  # fixed: moved return to end
 
 
def run_wr():
    train = pd.read_csv(TRAIN_DIR / "WR_train.csv")
    test = pd.read_csv(TEST_DIR / "WR_Test.csv")
 
    train["first_round"] = (train["round"] == 1).astype(int)
 
    train = add_wr_features(train)
    test = add_wr_features(test)
 
    features = [
        "height",
        "weight",
        "receiving_rec",
        "receiving_yds",
        "receiving_td",
        "receiving_ypr",
        "rec_per_game",
        "yds_per_game",
        "td_per_game",
        "td_per_rec",
        "win_pct",
        "volume_x_efficiency",
        "regular_season_wins",
        "regular_season_losses",
        "postseason_wins",
        "postseason_losses",
        "attended_combine",
        "forty",
        "vertical",
        "broad_jump",
        "conf_grouped",
        "forty_missing",
        "bench_missing",
        "vertical_missing",
        "broad_jump_missing",
        "cone_missing",
        "shuttle_missing",
    ]
 
    X_train = train[features].copy()
    y_train = train["first_round"].copy()
    X_test = test[features].copy()
 
    pipeline = build_pipeline(X_train)
    metrics = evaluate_model(pipeline, X_train, y_train)
 
    pipeline.fit(X_train, y_train)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
 
    raw = test[["name", "college_team", "college_conference"]].copy()
    raw["prob_first_round"] = test_probs
    raw = raw.sort_values("prob_first_round", ascending=False).reset_index(drop=True)
    raw["raw_rank"] = raw.index + 1
    raw["probability_tier"] = raw["prob_first_round"].apply(make_probability_tier)
 
    return metrics, raw
 
 
# -------------------------------------------------
# RB
# -------------------------------------------------
def add_rb_features(df):
    df = df.copy()
 
    df["total_games"] = df["regular_season_games"].fillna(0) + df["postseason_games"].fillna(0)
    df["total_wins"] = df["regular_season_wins"].fillna(0) + df["postseason_wins"].fillna(0)
    df["total_losses"] = df["regular_season_losses"].fillna(0) + df["postseason_losses"].fillna(0)
 
    df["rush_yds_per_game"] = safe_divide(df["rushing_yds"], df["total_games"])
    df["rush_td_per_game"] = safe_divide(df["rushing_td"], df["total_games"])
    df["rec_per_game"] = safe_divide(df["receiving_rec"], df["total_games"])
    df["rec_yds_per_game"] = safe_divide(df["receiving_yds"], df["total_games"])
    df["rec_td_per_game"] = safe_divide(df["receiving_td"], df["total_games"])
    df["scrimmage_yds"] = df["rushing_yds"].fillna(0) + df["receiving_yds"].fillna(0)
    df["scrimmage_td"] = df["rushing_td"].fillna(0) + df["receiving_td"].fillna(0)
    df["scrimmage_yds_per_game"] = safe_divide(df["scrimmage_yds"], df["total_games"])
    df["scrimmage_td_per_game"] = safe_divide(df["scrimmage_td"], df["total_games"])
    touches = df["rushing_car"].fillna(0) + df["receiving_rec"].fillna(0)
    df["yards_per_touch"] = safe_divide(df["scrimmage_yds"], touches)
    df["win_pct"] = safe_divide(df["total_wins"], df["total_wins"] + df["total_losses"])
 
    major_confs = {"SEC", "ACC", "BIG TEN", "BIG 12", "PAC-12", "PAC-10", "PAC-2"}
    df["conf_grouped"] = (
        df["college_conference"]
        .astype(str)
        .str.upper()
        .apply(lambda x: x if x in major_confs else "OTHER")
    )
 
    combine_cols = ["forty", "bench", "vertical", "broad_jump", "cone", "shuttle"]
    for col in combine_cols:
        df[col + "_missing"] = df[col].isnull().astype(int)
 
    return df  # fixed: moved return to end
 
 
def run_rb():
    train = pd.read_csv(TRAIN_DIR / "RB_train.csv")
    test = pd.read_csv(TEST_DIR / "RB_Test.csv")
 
    train["first_round"] = (train["round"] == 1).astype(int)
 
    train = add_rb_features(train)
    test = add_rb_features(test)
 
    features = [
        "height",
        "weight",
        "rushing_car",
        "rushing_yds",
        "rushing_td",
        "rushing_ypc",
        "receiving_rec",
        "receiving_yds",
        "receiving_td",
        "receiving_ypr",
        "rush_yds_per_game",
        "rush_td_per_game",
        "rec_per_game",
        "rec_yds_per_game",
        "rec_td_per_game",
        "scrimmage_yds",
        "scrimmage_td",
        "scrimmage_yds_per_game",
        "scrimmage_td_per_game",
        "yards_per_touch",
        "win_pct",
        "attended_combine",
        "forty",
        "vertical",
        "broad_jump",
        "conf_grouped",
        "forty_missing",
        "bench_missing",
        "vertical_missing",
        "broad_jump_missing",
        "cone_missing",
        "shuttle_missing",
    ]
 
    X_train = train[features].copy()
    y_train = train["first_round"].copy()
    X_test = test[features].copy()
 
    pipeline = build_pipeline(X_train)
    metrics = evaluate_model(pipeline, X_train, y_train)
 
    pipeline.fit(X_train, y_train)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
 
    raw = test[["name", "college_team", "college_conference"]].copy()
    raw["prob_first_round"] = test_probs
    raw = raw.sort_values("prob_first_round", ascending=False).reset_index(drop=True)
    raw["raw_rank"] = raw.index + 1
    raw["probability_tier"] = raw["prob_first_round"].apply(make_probability_tier)
 
    return metrics, raw
 
 
# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    qb_metrics, qb_raw = run_qb()
    wr_metrics, wr_raw = run_wr()
    rb_metrics, rb_raw = run_rb()
 
    qb_raw.to_csv("qb_raw_rankings.csv", index=False)
    wr_raw.to_csv("wr_raw_rankings.csv", index=False)
    rb_raw.to_csv("rb_raw_rankings.csv", index=False)
 
    print("=" * 80)
    print("STRAIGHT ANALYTICS MODEL STRENGTH")
    print("=" * 80)
    print("QB:", qb_metrics)
    print("WR:", wr_metrics)
    print("RB:", rb_metrics)
 
    print("\n" + "=" * 80)
    print("QB RAW RANKINGS")
    print("=" * 80)
    print(qb_raw.to_string(index=False))
 
    print("\n" + "=" * 80)
    print("WR RAW RANKINGS")
    print("=" * 80)
    print(wr_raw.to_string(index=False))
 
    print("\n" + "=" * 80)
    print("RB RAW RANKINGS")
    print("=" * 80)
    print(rb_raw.to_string(index=False))
 
    print("\nSaved CSV outputs to current folder.")
 
 
if __name__ == "__main__":
    main()