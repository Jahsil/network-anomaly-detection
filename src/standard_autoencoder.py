import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
TRAIN_PATH = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_PATH = DATA_DIR / "UNSW_NB15_testing-set.csv"
OUT_DIR = PROJECT_DIR / "outputs" / "standard"

MODEL_NAME = "standard"
SEEDS = [42, 43, 44]
VALIDATION_SIZE = 0.20
THRESHOLD_PERCENTILE = 95
USE_LOG_TRANSFORM = True
LOG_TRANSFORM_MIN_MAX = 1000
HIDDEN_UNITS = 64
BOTTLENECK_UNITS = 32
EPOCHS = 50
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 5
ROBUSTNESS_NOISE = [0.0, 0.1, 0.3, 0.5]   # noise added to test inputs


# 2. Data
def load_data():
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "\nDataset files not found. Download them from "
            "https://research.unsw.edu.au/projects/unsw-nb15-dataset\n"
            f"and place them in {DATA_DIR}:\n  {TRAIN_PATH.name}\n  {TEST_PATH.name}\n"
        )
    train_df, test_df = pd.read_csv(TRAIN_PATH), pd.read_csv(TEST_PATH)
    for name, frame in [("training", train_df), ("testing", test_df)]:
        if "label" not in frame.columns:
            raise ValueError(f"The {name} CSV has no 'label' column.")
    return train_df, test_df


def prepare_features(train_df, test_df):
 
    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()
    drop = ["label", "attack_cat", "id"]
    X_train = train_df.drop(columns=drop, errors="ignore").copy()
    X_test = test_df.drop(columns=drop, errors="ignore").copy()
    X_test = X_test.reindex(columns=X_train.columns)
    if "attack_cat" in test_df.columns:
        attack_cat = test_df["attack_cat"].astype(str).str.strip().to_numpy()
    else:
        attack_cat = np.where(y_test == 1, "attack", "Normal")
    return X_train, X_test, y_train, y_test, attack_cat


def safe_log1p(values):
    return np.log1p(np.clip(values, 0, None))


def build_preprocessor(X_fit):
 
    categorical = X_fit.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [c for c in X_fit.columns if c not in categorical]
    skewed = []
    if USE_LOG_TRANSFORM:
        skewed = [c for c in numeric
                  if X_fit[c].min() >= 0 and X_fit[c].max() > LOG_TRANSFORM_MIN_MAX]
    plain = [c for c in numeric if c not in skewed]
    skewed_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                            ("log", FunctionTransformer(safe_log1p)),
                            ("scaler", StandardScaler())])
    plain_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                           ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("skewed", skewed_pipe, skewed),
                              ("numeric", plain_pipe, plain),
                              ("categorical", cat_pipe, categorical)], remainder="drop")


# 3. Model
def build_autoencoder(input_dim, name=MODEL_NAME):
   
    inputs = keras.Input(shape=(input_dim,), name="network_flow")
    x = layers.Dense(HIDDEN_UNITS, activation="relu", name="encoder_1")(inputs)
    x = layers.Dense(BOTTLENECK_UNITS, activation="relu", name="bottleneck")(x)
    x = layers.Dense(HIDDEN_UNITS, activation="relu", name="decoder_1")(x)
    outputs = layers.Dense(input_dim, activation="linear", name="reconstruction")(x)
    model = keras.Model(inputs, outputs, name=name)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss="mean_squared_error")
    return model


def train_model(model, X_fit, X_val):

    stopper = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=EARLY_STOPPING_PATIENCE, restore_best_weights=True)
    return model.fit(X_fit, X_fit, validation_data=(X_val, X_val), epochs=EPOCHS,
                     batch_size=BATCH_SIZE, shuffle=True, callbacks=[stopper], verbose=2)


# 4. Scoring and metrics
def reconstruction_errors(model, features):
    reconstructed = model.predict(features, batch_size=BATCH_SIZE, verbose=0)
    return np.mean(np.square(features - reconstructed), axis=1)


def evaluate(y_true, errors, threshold):
    y_pred = (errors > threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    p, r, _ = precision_recall_curve(y_true, errors)
    oracle_f1 = float(np.max(2 * p * r / np.clip(p + r, 1e-12, None)))
    return {"threshold": float(threshold), "precision": precision, "recall": recall,
            "f1": f1, "false_positive_rate": fp / max(fp + tn, 1),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "roc_auc": roc_auc_score(y_true, errors),
            "pr_auc": average_precision_score(y_true, errors),
            "oracle_f1": oracle_f1}


def robustness_rows(model, X_test, y_test, threshold, seed):
    
    rows = []
    for noise in ROBUSTNESS_NOISE:
        rng = np.random.default_rng(10_000 + seed)
        noisy = X_test + rng.normal(0, noise, X_test.shape).astype(np.float32)
        metrics = evaluate(y_test, reconstruction_errors(model, noisy), threshold)
        rows.append({"model": MODEL_NAME, "seed": seed, "test_noise": noise, **metrics})
    return rows


# 5. Experiment
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("STANDARD AUTOENCODER | UNSW-NB15")
    print("=" * 70)
    train_df, test_df = load_data()
    X_train, X_test, y_train, y_test, attack_cat = prepare_features(train_df, test_df)
    print(f"Train {train_df.shape} | Test {test_df.shape}")
    print("Train labels:", dict(pd.Series(y_train).value_counts().sort_index()))
    print("Test labels: ", dict(pd.Series(y_test).value_counts().sort_index()))
    X_normal = X_train.loc[y_train == 0].copy()
    print(f"Normal flows used for learning: {len(X_normal):,}")

    metric_rows, robust_rows, histories, arrays = [], [], {MODEL_NAME: {}}, {}
    for seed in SEEDS:
        print(f"\n--- seed {seed} ---")
        X_fit, X_val = train_test_split(X_normal, test_size=VALIDATION_SIZE,
                                        random_state=seed, shuffle=True)
        pre = build_preprocessor(X_fit)
        X_fit_p = np.asarray(pre.fit_transform(X_fit), dtype=np.float32)
        X_val_p = np.asarray(pre.transform(X_val), dtype=np.float32)
        X_test_p = np.asarray(pre.transform(X_test), dtype=np.float32)
        print(f"features={X_fit_p.shape[1]} fit={len(X_fit_p):,} val={len(X_val_p):,}")

        tf.keras.utils.set_random_seed(seed)   # same init as the denoising models
        model = build_autoencoder(X_fit_p.shape[1])
        if seed == SEEDS[0]:
            model.summary()
        history = train_model(model, X_fit_p, X_val_p)

        threshold = float(np.percentile(reconstruction_errors(model, X_val_p),
                                        THRESHOLD_PERCENTILE))
        test_errors = reconstruction_errors(model, X_test_p)
        metrics = evaluate(y_test, test_errors, threshold)
        metrics.update({"model": MODEL_NAME, "noise_std": 0.0, "seed": seed,
                        "epochs_run": len(history.history["loss"]),
                        "best_val_loss": float(np.min(history.history["val_loss"]))})
        metric_rows.append(metrics)
        robust_rows += robustness_rows(model, X_test_p, y_test, threshold, seed)
        histories[MODEL_NAME][str(seed)] = {k: [float(v) for v in vals]
                                            for k, vals in history.history.items()}
        arrays[f"{MODEL_NAME}__seed{seed}"] = test_errors
        model.save(OUT_DIR / f"{MODEL_NAME}_seed{seed}.keras")
        print(f"threshold={threshold:.5f} F1={metrics['f1']:.4f} "
              f"recall={metrics['recall']:.4f} precision={metrics['precision']:.4f} "
              f"ROC-AUC={metrics['roc_auc']:.4f}")

    pd.DataFrame(metric_rows).to_csv(OUT_DIR / "metrics.csv", index=False)
    pd.DataFrame(robust_rows).to_csv(OUT_DIR / "robustness.csv", index=False)
    (OUT_DIR / "histories.json").write_text(json.dumps(histories))
    np.savez_compressed(OUT_DIR / "test_errors.npz", y_test=y_test,
                        attack_cat=attack_cat.astype(str), **arrays)
    print(f"\nSaved results to {OUT_DIR}")


if __name__ == "__main__":
    main()