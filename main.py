
import sys
import joblib
import warnings
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

CSV_PATH = "cardio_train (1).csv"
MODEL_PATH = "best_cardio_model.joblib"

TARGET_CANDIDATES = ["cardio", "active"]

RANDOM_STATE = 42


# -----------------------------------------
# 2. LOAD AND CLEAN DATA
# -----------------------------------------

def clean_blood_pressure(df):

    if "ap_hi" in df.columns and "ap_lo" in df.columns:

        df["ap_hi"] = pd.to_numeric(
            df["ap_hi"], errors="coerce"
        )

        df["ap_lo"] = pd.to_numeric(
            df["ap_lo"], errors="coerce"
        )

        # Remove unrealistic blood pressure values

        df.loc[
            (df["ap_hi"] < 60) |
            (df["ap_hi"] > 250),
            "ap_hi"
        ] = None

        df.loc[
            (df["ap_lo"] < 30) |
            (df["ap_lo"] > 200),
            "ap_lo"
        ] = None

        # Systolic pressure must be greater than diastolic

        invalid = df["ap_hi"] <= df["ap_lo"]

        df.loc[invalid, ["ap_hi", "ap_lo"]] = None

    return df


def load_and_clean(csv_path):

    print("\nLoading dataset...")

    df = pd.read_csv(
        csv_path,
        sep=None,
        engine="python"
    )

    # Remove unwanted spaces from column names

    df.columns = df.columns.str.strip()

    print("Original dataset shape:", df.shape)

    # Select target column

    target = None

    for candidate in TARGET_CANDIDATES:

        if candidate in df.columns:
            target = candidate
            break

    if target is None:
        raise ValueError(
            "Target column not found. "
            "Expected 'cardio' or 'active'."
        )

    if target != "cardio":
        warnings.warn(
            "The cardio column is missing. "
            "Using active as the target instead."
        )

    print("Selected target column:", target)

    # Remove ID column

    if "id" in df.columns:
        df.drop(columns=["id"], inplace=True)

    # Remove duplicate records

    df.drop_duplicates(inplace=True)

    # Remove rows with missing target values

    df.dropna(subset=[target], inplace=True)

    # Target must contain only 0 and 1

    df = df[df[target].isin([0, 1])]

    df[target] = df[target].astype(int)

    # Convert age from days to years

    if "age" in df.columns:
        df["age"] = df["age"] / 365.25

    # Clean blood pressure

    df = clean_blood_pressure(df)

    print("Cleaned dataset shape:", df.shape)

    print("\nTarget distribution:")

    print(df[target].value_counts())

    return df, target


# -----------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# -----------------------------------------

def plot_eda(df, target):

    print("\nGenerating EDA graphs...")

    # Target distribution

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x=target
    )

    plt.title("Cardiovascular Disease Distribution")
    plt.xlabel("Cardio (0 = No Disease, 1 = Disease)")
    plt.ylabel("Number of Patients")

    plt.tight_layout()
    plt.savefig("01_target_distribution.png")
    plt.close()

    # Numerical histograms

    numeric_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    df[numeric_columns].hist(
        figsize=(14, 10),
        bins=30
    )

    plt.suptitle("Numerical Feature Distributions")

    plt.tight_layout()
    plt.savefig("02_numeric_histograms.png")
    plt.close()

    # Correlation matrix

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Matrix")

    plt.tight_layout()
    plt.savefig("03_correlation_matrix.png")
    plt.close()

    print("EDA graphs saved successfully.")


# -----------------------------------------
# 4. DATA PREPROCESSING
# -----------------------------------------

def build_preprocessor(X):

    # Identify numerical and categorical columns

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Numerical preprocessing

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Categorical preprocessing

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine preprocessing

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                numeric_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    return preprocessor


# -----------------------------------------
# 5. MODEL COMPARISON
# -----------------------------------------

def compare_models(X_train, y_train):

    print("\nComparing machine learning models...")

    preprocessor = build_preprocessor(X_train)

    models = {

        "SGD Classifier": SGDClassifier(
            loss="log_loss",
            max_iter=1000,
            tol=0.01,
            random_state=RANDOM_STATE
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            random_state=RANDOM_STATE
        ),

        "Logistic Regression": LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]

    results = []

    pipelines = {}

    for name, model in models.items():

        print("\nTraining:", name)

        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model)
            ]
        )

        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        result = {
            "Model": name,
            "Accuracy": scores["test_accuracy"].mean(),
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1 Score": scores["test_f1"].mean(),
            "ROC AUC": scores["test_roc_auc"].mean()
        }

        results.append(result)

        pipelines[name] = pipe

        print("Accuracy:", round(result["Accuracy"], 4))
        print("ROC AUC:", round(result["ROC AUC"], 4))

    results_df = pd.DataFrame(results)

    results_df.sort_values(
        by="ROC AUC",
        ascending=False,
        inplace=True
    )

    print("\nMODEL COMPARISON RESULTS")

    print(
        results_df.to_string(index=False)
    )

    results_df.to_csv(
        "model_comparison_results.csv",
        index=False
    )

    return results_df, pipelines


# -----------------------------------------
# 6. TEST DATA EVALUATION
# -----------------------------------------

def evaluate_on_test(model, X_test, y_test):

    print("\nEvaluating best model...")

    predictions = model.predict(X_test)

    # Get probability for class 1

    probabilities = model.predict_proba(X_test)

    class_one_index = list(
        model.classes_
    ).index(1)

    risk_probabilities = probabilities[
        :, class_one_index
    ]

    # Evaluation metrics

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        risk_probabilities
    )

    print("\nFINAL MODEL PERFORMANCE")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(auc, 4))

    print("\nClassification Report")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )


# -----------------------------------------
# 7. PATIENT PREDICTION
# -----------------------------------------

def predict_patient_report(
    model_path,
    patient_data
):

    model = joblib.load(model_path)

    patient_df = pd.DataFrame(
        [patient_data]
    )

    # Convert age from days to years if supplied in days

    if "age" in patient_df.columns:
        if patient_df["age"].iloc[0] > 120:
            patient_df["age"] = (
                patient_df["age"] / 365.25
            )

    patient_df = clean_blood_pressure(
        patient_df
    )

    # Ensure that all training features are present

    required_features = list(
        model.feature_names_in_
    )

    patient_df = patient_df.reindex(
        columns=required_features
    )

    prediction = model.predict(
        patient_df
    )[0]

    probabilities = model.predict_proba(
        patient_df
    )[0]

    class_one_index = list(
        model.classes_
    ).index(1)

    risk_probability = probabilities[
        class_one_index
    ]

    result = {
        "has_cardiovascular_disease": bool(
            prediction == 1
        ),

        "prediction_label": (
            "Cardiovascular Disease Detected"
            if prediction == 1
            else "No Cardiovascular Disease Detected"
        ),

        "risk_probability": round(
            float(risk_probability) * 100,
            2
        )
    }

    return result


# -----------------------------------------
# 8. MAIN PROGRAM
# -----------------------------------------

def main(csv_path):

    # Load dataset

    df, target = load_and_clean(csv_path)

    # Generate EDA graphs

    plot_eda(df, target)

    # Separate features and target

    X = df.drop(columns=[target])

    y = df[target]

    # Train-test split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Compare models

    results_df, pipelines = compare_models(
        X_train,
        y_train
    )

    # Select best model based on ROC AUC

    best_model_name = results_df.iloc[0]["Model"]

    best_model = pipelines[best_model_name]

    print("\nBest Model:", best_model_name)

    # Train the selected model

    print("\nTraining the best model...")

    best_model.fit(
        X_train,
        y_train
    )

    # Evaluate model

    evaluate_on_test(
        best_model,
        X_test,
        y_test
    )

    # Save model

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    print("\nModel saved successfully:", MODEL_PATH)

    # Predict the first test patient

    sample_patient = X_test.iloc[0].to_dict()

    report = predict_patient_report(
        MODEL_PATH,
        sample_patient
    )

    print("\nSAMPLE PATIENT PREDICTION")

    print(report)

    print("\nPROJECT COMPLETED SUCCESSFULLY!")


# -----------------------------------------
# 9. PROGRAM EXECUTION
# -----------------------------------------

if __name__ == "__main__":

    csv_file = (
        sys.argv[1]
        if len(sys.argv) > 1
        else CSV_PATH
    )

    main(csv_file)
