# Databricks notebook source
# MAGIC %md
# MAGIC **Patient-level analysis**
# MAGIC
# MAGIC - Patient-level anomaly detection: identifies members with unusual utilization patterns across providers, procedures, and quantities.
# MAGIC - IF, LOF, IF & LOF, KMeans, Auto Encoder, SVM.
# MAGIC
# MAGIC Train and save models.
# MAGIC
# MAGIC Feature creation and scaling come from `score_helper`, unchanged, and the saved files keep their names, so the scoring notebook needs no change. Changes from the Jul 2026 version:
# MAGIC - Existing artifacts for this version are copied to a backup folder before anything is overwritten.
# MAGIC - Code and ID columns are read as text; the date filter compares dates, not strings; missing member IDs are dropped whatever form they take.
# MAGIC - KMeans centroids are fitted on the bulk of patients. Before, an isolated extreme patient got a centroid of its own and so a distance near zero.
# MAGIC - The autoencoder is seeded, and its validation rows are a random 20% (Keras otherwise takes the last 20% of rows, in member-ID order).
# MAGIC - Two check cells print what the feature matrix and the trained models key on. Run this notebook after the provider training notebook (it reads that notebook's hot-encoding column list).

# COMMAND ----------

import glob
import json
import os
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import BatchNormalization, Dense, Input, LeakyReLU
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

warnings.filterwarnings("ignore", category=UserWarning, module="threadpoolctl")
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
pd.options.display.float_format = "{:,.6f}".format

# COMMAND ----------

ROOT = "sedo.senou@azahcccs.gov"

workspace_path = dbutils.entry_point.getDbutils().notebook().getContext().notebookPath().get()
local_path = Path("/Workspace") / workspace_path.lstrip("/")
project = (local_path.parent.parent.parent / "data" / "project.txt").read_text().strip()
prefix = Path(f"/Workspace/Users/{ROOT}/Projects/{project}/data/prefix.txt").read_text().strip()
version = Path(f"/Workspace/Users/{ROOT}/Projects/{project}/data/version.txt").read_text().strip()

infix = "patient"
member_id = "MEMBER_KEY"
provider_id = "SProv_ID"

file_title = f"{prefix}_{infix}"

start_date = "2023-11-01"
end_date = "2026-04-30"
if_anomaly_threshold = -0.005

SEED = 23
KMEANS_MIN_CLUSTER_SHARE = 0.002  # a cluster holding under 0.2% of patients (at least 5) is treated as outliers, not as a centroid
KMEANS_MAX_SET_ASIDE = 0.10       # never set aside more than 10% of patients this way
TOP_SHARE = 0.05                  # used by the check cells only: the top 5% by score

# Code and ID columns stay text when the files are read
TEXT_COLS = ["MEMBER_KEY", "SProv_ID", "BProv_ID", "PROC_CD", "DIAG_CD_1", "DIAG_CD_2", "DIAG_CD_3", "DIAG_CD_4",
             "PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4"]

DATA_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/data"
RESULT_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/results_data"
MODEL_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/models"
ARTIFACT_PATH = f"{MODEL_ROOT}/{file_title}_pipeline_artifacts_{version}.pkl"

sys.path.append(f"/Workspace/Users/{ROOT}/Projects/{project}")
from score_helper import *

# COMMAND ----------

# MAGIC %md
# MAGIC Back up the artifacts this run will overwrite

# COMMAND ----------

existing = glob.glob(f"{MODEL_ROOT}/{file_title}_*_{version}.pkl")
if existing:
    backup_dir = f"{MODEL_ROOT}/backup_{file_title}_{version}_{datetime.now():%Y%m%d_%H%M}"
    os.makedirs(backup_dir, exist_ok=True)
    for path in existing:
        try:
            shutil.copy2(path, backup_dir)
        except OSError as error:
            print(f"NOT backed up: {path} ({error})")
    print(f"{len(existing)} existing {version} files copied to {backup_dir}")
else:
    print(f"No existing {version} artifacts for {file_title}")

# COMMAND ----------

# Load hotencoding columns (written by the provider training notebook)
hotencoding_columns_path = f"{DATA_ROOT}/{prefix}_provider_hot_encoding_columns_{version}.json"
if not os.path.exists(hotencoding_columns_path):
    raise FileNotFoundError(f"{hotencoding_columns_path} not found: run the provider training notebook for {version} first.")
with open(hotencoding_columns_path, "r") as f:
    hotencoding_columns = json.load(f)

print(f"OHE columns ({len(hotencoding_columns)}): {hotencoding_columns}")

# COMMAND ----------

# Load and filter training data
df = pd.concat(
    [
        pd.read_csv(f"{DATA_ROOT}/{prefix}_train_and_test_data_overuse_encounter_{i}.csv.gz", compression="gzip",
                    low_memory=False, dtype={c: str for c in TEXT_COLS})
        for i in range(5)
    ],
    ignore_index=True,
)

service_date = pd.to_datetime(df["SRV_BEG_CALENDAR_KEY"])
in_window = (service_date >= start_date) & (service_date <= end_date)
train_df = df[in_window].reset_index(drop=True)
print(f"In the window {service_date[in_window].min().date()} to {service_date[in_window].max().date()}: "
      f"{len(train_df):,} claim lines, {train_df[member_id].nunique():,} patients")

# Lines without a member ID cannot be assigned to a patient
member = train_df[member_id].astype("string").str.strip()
has_member = member.notna() & ~member.isin(["", "NA", "nan", "None", "<NA>"])
train_df = train_df[has_member].reset_index(drop=True)
train_df[member_id] = member[has_member].astype(str).to_numpy()
print(f"Without a member ID: {(~has_member).sum():,} lines dropped")

# Activity filter: only patients with payment
paid_per_patient = train_df.groupby(member_id)["PMT_AMT"].transform("sum")
print(f"Patients with no payment in the window: {train_df.loc[paid_per_patient <= 0, member_id].nunique():,} patients, "
      f"{(paid_per_patient <= 0).sum():,} lines dropped")
train_df = train_df[paid_per_patient > 0].reset_index(drop=True)

print(f"Training data: {len(train_df):,} claim lines")
print(f"Unique patients: {train_df[member_id].nunique():,}")
print(f"Unique providers: {train_df[provider_id].nunique():,}")

# COMMAND ----------

# Feature Creation

patient_features, artifacts = create_patient_features_df(
    train_df, hotencoding_columns, member_id, provider_id,
    mode="train"
)

# Add patient-level quantity features
patient_features = create_patient_level_qty_features(
    train_df, patient_features, provider_id, member_id
)

print(f"Patient feature matrix: {patient_features.shape}")
print(f"Columns: {list(patient_features.columns)}")

# COMMAND ----------

# MAGIC %md
# MAGIC Check 1: what is in the feature matrix
# MAGIC
# MAGIC Prints only; nothing is changed. Read:
# MAGIC - **Features that rise with the patient's line count**: most columns are counts over the window (lines by place of service, by procedure category, by anomaly class; visits by lines per visit; distinct codes). If most of the list is here, the models will mainly rank patients by how many lines they have.
# MAGIC - **Demographic columns**: gender, metro or rural, reservation and age group are model inputs. A value held by few patients becomes an extreme value after scaling, so the models can flag a patient for who they are.
# MAGIC - **Rare columns**: non-zero for under 2% of patients; same effect.

# COMMAND ----------

feature_names = [c for c in patient_features.columns if c != member_id]
F = patient_features[feature_names].apply(pd.to_numeric, errors="coerce")

patient_stats = train_df.groupby(member_id).agg(
    lines=(provider_id, "size"), providers=(provider_id, "nunique"), service_days=("SRV_BEG_CALENDAR_KEY", "nunique"))
patient_stats = patient_stats.reindex(patient_features[member_id].astype(str))
patient_lines = patient_stats["lines"].to_numpy()

print(f"Patients: {len(F):,}; features: {len(feature_names)}")
print("Per patient          median    90th pct       max")
for name in ("lines", "providers", "service_days"):
    values = patient_stats[name]
    print(f"  {name:<16}{values.median():>9,.0f}{values.quantile(0.9):>12,.0f}{values.max():>10,.0f}")
print(f"Patients with 1 or 2 lines: {(patient_lines <= 2).mean():.0%}")

constant = [c for c in feature_names if F[c].nunique(dropna=False) <= 1]
print(f"\nFeatures with one value for every patient: {constant}")
varying = [c for c in feature_names if c not in constant]
duplicated = F[varying].T.duplicated(keep=False)
print(f"Features identical to another feature: {list(duplicated[duplicated].index)}")

size_corr = F[varying].corrwith(pd.Series(patient_lines, index=F.index), method="spearman")
print(f"\nFeatures that rise with the patient's line count (rank correlation above 0.5): {(size_corr > 0.5).sum()} of {len(feature_names)}")
print(size_corr.sort_values(ascending=False).head(12).to_string(float_format="{:.2f}".format))

demographic = [c for c in feature_names if c.startswith(("GENDER_", "METRO_RURAL_", "RESERVATION_IND_", "patient_age_group_"))]
print(f"\nDemographic columns used as model inputs ({len(demographic)}), with the share of patients holding each value:")
print((F[demographic] != 0).mean().sort_values().to_string(float_format="{:.1%}".format))

rare = (F[varying] != 0).mean()
rare = rare[rare < 0.02].sort_values()
print(f"\nFeatures that are non-zero for under 2% of patients: {len(rare)} of {len(feature_names)}")
print(rare.head(15).to_string(float_format="{:.2%}".format))

# COMMAND ----------

patient_features_scaled, scaler = scale_features(
    patient_features, member_id, mode="train"
)
artifacts["scaler"] = scaler

print(f"Scaled: {patient_features_scaled.shape}")
print(f"Scaler mean range: [{scaler.mean_.min():.4f}, {scaler.mean_.max():.4f}]")

# COMMAND ----------

os.makedirs(MODEL_ROOT, exist_ok=True)
save_artifacts(artifacts, ARTIFACT_PATH)
print(f"Saved pipeline artifacts to {ARTIFACT_PATH}")
print(f"  Features: {len(artifacts['expected_features'])} columns")
print(f"  Survived diag-proc pairs: {len(artifacts.get('survived_diag_proc_cols', []))}")
print(f"  Survived proc-mod pairs: {len(artifacts.get('survived_proc_mod_cols', []))}")
print(f"  Encoder categories: {len(artifacts['main_encoder'].categories_)}")

# COMMAND ----------

X = np.asarray(patient_features_scaled, dtype=float)
n_patients, input_dim = X.shape
patient_scores = pd.DataFrame({member_id: patient_features[member_id].to_numpy()})


def leaky_relu():
    """LeakyReLU with slope 0.01 (the argument is `negative_slope` in Keras 3 and `alpha` before)."""
    try:
        return LeakyReLU(negative_slope=0.01)
    except TypeError:
        return LeakyReLU(alpha=0.01)


def fit_bulk_kmeans(data, n_clusters, min_cluster_size, max_set_aside, random_state):
    """
    KMeans whose centroids describe the bulk of patients.

    Plain KMeans gives an isolated extreme patient its own centroid, so its distance to the nearest
    centroid is about zero and it looks ordinary. Here, clusters under `min_cluster_size` are treated
    as outliers: their patients are set aside and the centroids are refitted on the rest. The returned
    model is a normal KMeans, so scoring code (`kmeans.transform(...).min(axis=1)`) is unchanged.
    """
    keep = np.ones(len(data), dtype=bool)
    first_sizes = None
    for _ in range(10):
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit(data[keep])
        sizes = np.bincount(model.labels_, minlength=n_clusters)
        first_sizes = sizes if first_sizes is None else first_sizes
        small = np.isin(model.labels_, np.where(sizes < min_cluster_size)[0])
        if not small.any() or (~keep).sum() + small.sum() > max_set_aside * len(data):
            break
        keep[np.where(keep)[0][small]] = False
    return model, first_sizes, int((~keep).sum())


# Isolation Forest
iso_forest = IsolationForest(
    n_estimators=500,
    max_samples="auto",
    max_features=0.9,
    contamination="auto",
    random_state=SEED,
)
iso_forest.fit(X)

patient_scores["if_score"] = iso_forest.decision_function(X)
patient_scores["if_anomaly"] = iso_forest.predict(X)
n_if = int((patient_scores["if_anomaly"] == -1).sum())

joblib.dump(iso_forest, f"{MODEL_ROOT}/{file_title}_iso_forest_{version}.pkl")
print(f"IF anomalies: {n_if:,} / {n_patients:,} ({n_if / n_patients * 100:.1f}%)")


# Autoencoder
tf.keras.utils.set_random_seed(SEED)

bottleneck_dim = max(10, input_dim // 8)
layer1_dim = min(256, max(128, input_dim // 2))
layer2_dim = min(128, max(64, input_dim // 4))

print(f"AE architecture: {input_dim} > {layer1_dim} > {layer2_dim} > {bottleneck_dim} > {layer2_dim} > {layer1_dim} > {input_dim}")

input_layer = Input(shape=(input_dim,))
encoder = Dense(layer1_dim, kernel_regularizer=l2(0.001))(input_layer)
encoder = BatchNormalization()(encoder)
encoder = leaky_relu()(encoder)
encoder = Dense(layer2_dim, kernel_regularizer=l2(0.001))(encoder)
encoder = BatchNormalization()(encoder)
encoder = leaky_relu()(encoder)

bottleneck = Dense(bottleneck_dim, activation="linear")(encoder)

decoder = Dense(layer2_dim, kernel_regularizer=l2(0.001))(bottleneck)
decoder = BatchNormalization()(decoder)
decoder = leaky_relu()(decoder)
decoder = Dense(layer1_dim, kernel_regularizer=l2(0.001))(decoder)
decoder = BatchNormalization()(decoder)
decoder = leaky_relu()(decoder)
decoder = Dense(input_dim, activation="linear")(decoder)

autoencoder = Model(inputs=input_layer, outputs=decoder)
autoencoder.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0008),
    loss="mae",
)

batch_size = min(64, max(16, n_patients // 100))

# validation_split takes the LAST 20% of rows, so the rows are put in random order first
ae_rows = X[np.random.default_rng(SEED).permutation(n_patients)].astype("float32")
early_stopping = EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)
history = autoencoder.fit(
    ae_rows, ae_rows,
    epochs=100, batch_size=batch_size, validation_split=0.2,
    callbacks=[early_stopping], verbose=0,
)
print(f"  AE trained: {len(history.history['loss'])} epochs; loss {history.history['loss'][-1]:.3f}, "
      f"validation loss {min(history.history['val_loss']):.3f}")

reconstructions = autoencoder.predict(X.astype("float32"), verbose=0)
patient_scores["reconstruction_error"] = np.mean((X - reconstructions) ** 2, axis=1)

for t in [90, 95, 97, 99.5]:
    thresh = np.percentile(patient_scores["reconstruction_error"], t)
    n = (patient_scores["reconstruction_error"] > thresh).sum()
    print(f"  AE anomalies at {t}th percentile: {n:,}")

joblib.dump(autoencoder, f"{MODEL_ROOT}/{file_title}_autoencoder_{version}.pkl")


# One-Class SVM
ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
ocsvm.fit(X)

patient_scores["svm_score"] = ocsvm.decision_function(X)
patient_scores["svm_anomaly"] = ocsvm.predict(X)
n_svm = int((patient_scores["svm_anomaly"] == -1).sum())

joblib.dump(ocsvm, f"{MODEL_ROOT}/{file_title}_ocsvm_{version}.pkl")
print(f"SVM anomalies: {n_svm:,} / {n_patients:,} ({n_svm / n_patients * 100:.1f}%)")


# KMeans
best_n = max(3, int(np.sqrt(n_patients) // 2))
min_cluster_size = max(5, int(KMEANS_MIN_CLUSTER_SHARE * n_patients))
kmeans, kmeans_first_sizes, kmeans_set_aside = fit_bulk_kmeans(X, best_n, min_cluster_size, KMEANS_MAX_SET_ASIDE, SEED)
print(f"KMeans clusters: {best_n} (for {n_patients:,} patients); {kmeans_set_aside:,} patients in clusters under "
      f"{min_cluster_size} members were set aside as outliers; {(kmeans_first_sizes < min_cluster_size).sum()} such clusters at the first fit")

distances = kmeans.transform(X).min(axis=1)
patient_scores["kmeans_distance"] = distances
km_thresh = np.percentile(distances, 95)
n_km = int((distances > km_thresh).sum())

joblib.dump(kmeans, f"{MODEL_ROOT}/{file_title}_kmeans_{version}.pkl")
print(f"KMeans anomalies (>95th pctl): {n_km:,}")


# LOF (transductive: not saved)
neighbors = min(max(int(np.sqrt(n_patients)), 15), 20)

lof = LocalOutlierFactor(n_neighbors=neighbors, metric="minkowski", p=2)
lof.fit(X)

patient_scores["lof_score"] = lof.negative_outlier_factor_
lof_thresh = np.percentile(lof.negative_outlier_factor_, 5)
patient_scores["lof_anomaly"] = (lof.negative_outlier_factor_ < lof_thresh).astype(int)

n_lof = int(patient_scores["lof_anomaly"].sum())
print(f"LOF anomalies: {n_lof:,} (neighbors={neighbors})")
print("LOF is transductive: not saved, must re-fit during scoring")

# COMMAND ----------

# MAGIC %md
# MAGIC Check 2: what the trained models key on
# MAGIC
# MAGIC Scores for every patient in the training window, turned so that higher is more unusual. Read:
# MAGIC - **Size**: a score that tracks the patient's line count, with a top 5% far above the typical patient, is a volume ranking. High utilization is a signal worth having, but it does not need five models.
# MAGIC - **Agreement**: models that agree above about 0.9 are close to one model counted several times.
# MAGIC - **Columns behind the top 5%**: the column with the largest scaled value for each top patient. Demographics or a rare place of service here means the model is ranking who the patient is or where they were seen.
# MAGIC - **Demographics in the top 5%**: a value much more common in the top 5% than among all patients is being flagged for itself.
# MAGIC
# MAGIC The last table has no member IDs on purpose; the scores file written at the end does.

# COMMAND ----------

unusual = pd.DataFrame({
    "Isolation Forest": -patient_scores["if_score"],
    "Autoencoder": patient_scores["reconstruction_error"],
    "One-Class SVM": -patient_scores["svm_score"],
    "KMeans": patient_scores["kmeans_distance"],
    "LOF": -patient_scores["lof_score"],
})
unusual["Average rank"] = unusual.rank(pct=True).mean(axis=1)

n_top = max(1, int(TOP_SHARE * n_patients))
log_lines = pd.Series(np.log1p(patient_lines))
providers_per_patient = patient_stats["providers"].to_numpy()
profile = {}
for name in unusual:
    top = np.argsort(-unusual[name].to_numpy())[:n_top]
    profile[name] = {
        "score vs lines (rank correlation)": f"{unusual[name].corr(log_lines, method='spearman'):+.2f}",
        f"top {TOP_SHARE:.0%}: median lines": f"{np.median(patient_lines[top]):,.0f}",
        f"top {TOP_SHARE:.0%}: median providers": f"{np.median(providers_per_patient[top]):,.0f}",
    }
print(f"All patients: median {np.median(patient_lines):,.0f} lines, {np.median(providers_per_patient):,.0f} providers. Top {TOP_SHARE:.0%} = {n_top:,} patients.")
print(pd.DataFrame(profile).to_string())

print("\nAgreement between models (rank correlation):")
print(unusual.drop(columns="Average rank").corr(method="spearman").to_string(float_format="{:.2f}".format))

top_overall = np.argsort(-unusual["Average rank"].to_numpy())[:n_top]
scaled_names = np.asarray(feature_names if len(feature_names) == input_dim else [f"feature_{i}" for i in range(input_dim)])
largest_column = pd.Series(scaled_names[np.abs(X[top_overall]).argmax(axis=1)])
print(f"\nColumn with the largest scaled value, for each of the top {n_top:,} patients by average rank (top 12):")
print(largest_column.value_counts().head(12).to_string())

in_top = np.zeros(n_patients, dtype=bool)
in_top[top_overall] = True
if demographic:
    held = F[demographic] != 0
    lift = pd.DataFrame({"all patients": held.mean(), f"top {TOP_SHARE:.0%}": held[in_top].mean()})
    lift["ratio"] = lift[f"top {TOP_SHARE:.0%}"] / lift["all patients"]
    print(f"\nDemographics: share of patients holding each value, all patients against the top {TOP_SHARE:.0%}:")
    print(lift.sort_values("ratio", ascending=False).to_string(formatters={
        "all patients": "{:.1%}".format, f"top {TOP_SHARE:.0%}": "{:.1%}".format, "ratio": "{:.1f}".format}))

column_max = np.abs(X).max(axis=0)
print(f"\nLargest scaled value per column: median {np.median(column_max):.0f}; columns above 20: {(column_max > 20).sum()} of {len(column_max)}")

rows = []
for rank, row in enumerate(top_overall[:15], start=1):
    reasons = [f"{scaled_names[j]} {F.iloc[row, j]:.3g} ({X[row, j]:+.1f})" for j in np.argsort(-np.abs(X[row]))[:3]]
    rows.append({"rank": rank, "lines": int(patient_lines[row]), "providers": int(providers_per_patient[row]),
                 "service days": int(patient_stats["service_days"].iloc[row]), "largest columns: value (scaled)": " | ".join(reasons)})
print("\nTop 15 patients by average rank (member IDs left out):")
print(pd.DataFrame(rows).to_string(index=False))

second_forest = IsolationForest(n_estimators=500, max_samples="auto", max_features=0.9, contamination="auto", random_state=SEED + 1).fit(X)
second_scores = -second_forest.score_samples(X)
first_top = set(np.argsort(-unusual["Isolation Forest"].to_numpy())[:n_top])
print(f"\nIsolation Forest with another seed: rank correlation {unusual['Isolation Forest'].corr(pd.Series(second_scores), method='spearman'):.2f}, "
      f"top {TOP_SHARE:.0%} overlap {len(first_top & set(np.argsort(-second_scores)[:n_top])) / n_top:.0%}")

os.makedirs(RESULT_ROOT, exist_ok=True)
training_scores_path = f"{RESULT_ROOT}/{file_title}_training_scores_{version}.csv"
patient_scores.assign(lines=patient_lines, providers=providers_per_patient, average_rank=unusual["Average rank"].to_numpy()).to_csv(training_scores_path, index=False)
print(f"Training-window scores (with member IDs): {training_scores_path}")

# COMMAND ----------

# Training Summary
print(f"\n{'=' * 60}")
print("PATIENT PERSPECTIVE TRAINING COMPLETE")
print(f"{'=' * 60}")
print(f"  Patients: {n_patients:,}")
print(f"  Features: {input_dim}")
print(f"  AE architecture: {input_dim} > {layer1_dim} > {layer2_dim} > {bottleneck_dim}")
print(f"  KMeans clusters: {best_n}")
print(f"  LOF neighbors: {neighbors}")
print("\nAnomaly counts:")
print(f"  IF:     {n_if:,}")
print(f"  AE:     {(patient_scores['reconstruction_error'] > np.percentile(patient_scores['reconstruction_error'], 95)).sum():,} (95th pctl)")
print(f"  SVM:    {n_svm:,}")
print(f"  KMeans: {n_km:,}")
print(f"  LOF:    {n_lof:,}")
print("\nSaved artifacts:")
print(f"  {ARTIFACT_PATH}")
print(f"  {MODEL_ROOT}/{file_title}_iso_forest_{version}.pkl")
print(f"  {MODEL_ROOT}/{file_title}_autoencoder_{version}.pkl")
print(f"  {MODEL_ROOT}/{file_title}_ocsvm_{version}.pkl")
print(f"  {MODEL_ROOT}/{file_title}_kmeans_{version}.pkl")
