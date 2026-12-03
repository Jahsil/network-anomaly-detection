
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers



# 1. Configuration


RANDOM_SEED = 42
EPOCHS = 30
BATCH_SIZE = 256
VALIDATION_SIZE = 0.20
THRESHOLD_PERCENTILE = 95

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
TRAIN_PATH = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_PATH = DATA_DIR / "UNSW_NB15_testing-set.csv"

np.random.seed(RANDOM_SEED)
tf.keras.utils.set_random_seed(RANDOM_SEED)



# 2. Load the dataset


def load_data():
    """Load the official UNSW-NB15 training and testing CSV files."""
    if not TRAIN_PATH.exists() or not TEST_PATH.exists():
        raise FileNotFoundError(
            "\nDataset files were not found.\n"
            "Download these files from:\n"
            "https://research.unsw.edu.au/projects/unsw-nb15-dataset\n\n"
            "Place both files in the project's data/ directory:\n"
            f"  {TRAIN_PATH.name}\n"
            f"  {TEST_PATH.name}\n"
        )

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    for name, frame in [("training", train_df), ("testing", test_df)]:
        if "label" not in frame.columns:
            raise ValueError(
                f"The {name} CSV does not contain the required 'label' column."
            )

    return train_df, test_df



# 3. Separate features from labels


def prepare_features(train_df, test_df):
    """
    Separate labels and remove target/identifier columns from the features.

    label is the binary target: 0 = normal, 1 = attack.
    attack_cat is not used as an input because it describes the attack class.
    id is an identifier rather than a behavioral network feature.
    """
    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    columns_to_drop = ["label", "attack_cat", "id"]

    X_train = train_df.drop(columns=columns_to_drop, errors="ignore").copy()
    X_test = test_df.drop(columns=columns_to_drop, errors="ignore").copy()

    # Ensure the test data has exactly the same feature columns and order.
    X_test = X_test.reindex(columns=X_train.columns)

    return X_train, X_test, y_train, y_test



# 4. Build the preprocessing pipeline


def build_preprocessor(X):
    """
    Impute missing values, scale numeric columns, and one-hot encode
    categorical columns. Fit this only on normal training data.
    """
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()
    numeric_columns = [
        column for column in X.columns
        if column not in categorical_columns
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )

    return preprocessor



# 5. Build the autoencoder


def build_autoencoder(input_dimension):

    inputs = keras.Input(shape=(input_dimension,), name="network_flow")

    encoded = layers.Dense(64, activation="relu", name="encoder_layer_1")(inputs)
    bottleneck = layers.Dense(32, activation="relu", name="bottleneck")(encoded)

    decoded = layers.Dense(64, activation="relu", name="decoder_layer_1")(
        bottleneck
    )
    reconstructed = layers.Dense(
        input_dimension, activation="linear", name="reconstruction"
    )(decoded)

    model = keras.Model(inputs=inputs, outputs=reconstructed, name="network_autoencoder")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mean_squared_error",
    )

    return model



# 6. Calculate reconstruction errors


def calculate_reconstruction_errors(model, features):
    """Calculate one mean squared reconstruction error for each flow."""
    reconstructed = model.predict(features, batch_size=BATCH_SIZE, verbose=0)
    errors = np.mean(np.square(features - reconstructed), axis=1)
    return errors



# 7. Main experiment


def main():
    print("=" * 65)
    print("UNSW-NB15 NETWORK ANOMALY DETECTION")
    print("First draft: Standard Autoencoder")
    print("=" * 65)

    # Load data.
    train_df, test_df = load_data()
    print(f"\nTraining dataset shape: {train_df.shape}")
    print(f"Testing dataset shape:  {test_df.shape}")

    # Separate labels and features.
    X_train, X_test, y_train, y_test = prepare_features(train_df, test_df)

    print("\nTraining labels (0 = normal, 1 = attack):")
    print(pd.Series(y_train).value_counts().sort_index())

    # Keep only normal flows for autoencoder training.
    normal_mask = y_train == 0
    X_normal = X_train.loc[normal_mask].copy()

    if len(X_normal) < 10:
        raise ValueError("Not enough normal training rows to train the model.")

    print(f"\nNormal training flows available: {len(X_normal):,}")

    # Hold out some normal flows for validation and threshold selection.
    X_fit, X_validation = train_test_split(
        X_normal,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_SEED,
        shuffle=True,
    )

    # Fit preprocessing ONLY on the normal fitting subset.
    preprocessor = build_preprocessor(X_fit)
    X_fit_processed = preprocessor.fit_transform(X_fit)
    X_validation_processed = preprocessor.transform(X_validation)
    X_test_processed = preprocessor.transform(X_test)

    # Convert transformed matrices to float32 arrays for TensorFlow.
    X_fit_processed = np.asarray(X_fit_processed, dtype=np.float32)
    X_validation_processed = np.asarray(X_validation_processed, dtype=np.float32)
    X_test_processed = np.asarray(X_test_processed, dtype=np.float32)

    print("\nPreprocessing complete.")
    print("Number of model input features:", X_fit_processed.shape[1])
    print("Autoencoder training rows:", X_fit_processed.shape[0])
    print("Normal validation rows:", X_validation_processed.shape[0])

    # Build the model.
    model = build_autoencoder(X_fit_processed.shape[1])
    print("\nAutoencoder architecture:")
    model.summary()

    # Stop training when validation reconstruction loss stops improving.
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    print("\nTraining autoencoder on normal traffic...")
    history = model.fit(
        X_fit_processed,
        X_fit_processed,
        validation_data=(X_validation_processed, X_validation_processed),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=[early_stopping],
        verbose=1,
    )

    # Select anomaly threshold from held-out normal validation errors.
    validation_errors = calculate_reconstruction_errors(
        model, X_validation_processed
    )
    threshold = float(np.percentile(validation_errors, THRESHOLD_PERCENTILE))

    # Evaluate on the separate test dataset.
    test_errors = calculate_reconstruction_errors(model, X_test_processed)
    y_pred = (test_errors > threshold).astype(int)

    print("\n" + "=" * 65)
    print("EVALUATION")
    print("=" * 65)
    print(
        f"Anomaly threshold ({THRESHOLD_PERCENTILE}th percentile "
        f"of normal validation errors): {threshold:.6f}"
    )

    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Attack"],
            zero_division=0,
        )
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    print(f"Attack precision: {precision:.4f}")
    print(f"Attack recall:    {recall:.4f}")
    print(f"Attack F1-score:  {f1:.4f}")

    # Save the trained model and useful experiment outputs.
    output_dir = PROJECT_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)

    model.save(output_dir / "standard_autoencoder.keras")
    pd.DataFrame(
        {
            "actual_label": y_test,
            "predicted_label": y_pred,
            "reconstruction_error": test_errors,
        }
    ).to_csv(output_dir / "test_reconstruction_errors.csv", index=False)

    pd.DataFrame(history.history).to_csv(
        output_dir / "training_history.csv", index=False
    )

    print(f"\nSaved model and experiment outputs to: {output_dir}")
    print("\nFirst-draft experiment complete.")


if __name__ == "__main__":
    main()
