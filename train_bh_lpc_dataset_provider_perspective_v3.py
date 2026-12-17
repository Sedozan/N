# Databricks notebook source
# MAGIC %md
# MAGIC **Provider-level analysis**
# MAGIC
# MAGIC Train and save the provider-perspective models: Isolation Forest, One-Class SVM, KMeans and an autoencoder. LOF is fitted at scoring time.
# MAGIC
# MAGIC Needs the Dec 2026 `score_helper.py` (peer-relative provider features). The helper calls, artifact names and scoring calls are the same as before; what changed:
# MAGIC - **Features** are rates and shares placed against the provider's peer group, discounted for the number of lines behind them. They are already on one scale, so `scale_features` is called with `already_scaled=True` and the saved scaler leaves them as they are.
# MAGIC - **Models are fitted on providers with at least `MIN_FIT_LINES` lines.** Every provider is still scored. Smaller providers are measured too loosely to define what normal looks like.
# MAGIC - **KMeans and the autoencoder are sized to the number of providers they are fitted on** (a few hundred). KMeans centroids describe the bulk of providers; the autoencoder is one hidden layer each side of the bottleneck, seeded, with random validation rows.
# MAGIC - Existing artifacts for this version are copied to a backup folder before anything is overwritten. Models trained before this change cannot be scored with the new helper (it says so); retrain first.
# MAGIC - The unscaled value of every feature, per provider, is saved to `results_data` for review and for the notes.

# COMMAND ----------

# Dependencies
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
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, BatchNormalization, LeakyReLU
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.cluster import KMeans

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

infix = "provider"
file_title = f"{prefix}_{infix}"

start_date = "2023-11-01"
end_date = "2026-04-30"
if_anomaly_threshold = -0.005

provider_id = "SProv_ID"

SEED = 23
MIN_FIT_LINES = 30                # providers with fewer lines in the training window are scored but not used to fit the models
KMEANS_MIN_CLUSTER_SHARE = 0.01   # a cluster holding under 1% of the fitted providers (at least 5) is treated as outliers, not as a centroid
KMEANS_MAX_SET_ASIDE = 0.10       # never set aside more than 10% of providers this way
AE_HIDDEN, AE_BOTTLENECK = 32, 8  # autoencoder: features -> 32 -> 8 -> 32 -> features
TOP_SHARE = 0.05                  # used by the check cells only: the top 5% by score

# Code columns stay text when the files are read
TEXT_COLS = ["SProv_ID", "BProv_ID", "PROC_CD", "DIAG_CD_1", "DIAG_CD_2", "DIAG_CD_3", "DIAG_CD_4",
             "PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4"]

DATA_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/data"
RESULT_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/results_data"
MODEL_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/models"

sys.path.append(f"/Workspace/Users/{ROOT}/Projects/{project}")
from score_helper import *

# COMMAND ----------

# MAGIC %md
# MAGIC Back up the artifacts this run will overwrite

# COMMAND ----------

existing = (
    glob.glob(f"{MODEL_ROOT}/{file_title}_*_{version}.pkl")
    + glob.glob(f"{DATA_ROOT}/expected_features_{file_title}_{version}.json")
    + glob.glob(f"{DATA_ROOT}/{file_title}_hot_encoding_columns_{version}.json")
)
if existing:
    backup_dir = f"{MODEL_ROOT}/backup_{file_title}_{version}_{datetime.now():%Y%m%d_%H%M}"
    os.makedirs(backup_dir, exist_ok=True)
    for path in existing:
        try:
            shutil.copy2(path, backup_dir)
        except OSError as error:
            print(f"NOT backed up: {path} ({error})")
    print(f"{len(existing)} existing {version} files copied to {backup_dir}")
    print("Artifacts that score_helper writes on its own (frequency maps, encoders) are not covered: check before relying on this backup.")
else:
    print(f"No existing {version} artifacts for {file_title}")

# COMMAND ----------

# Hot-Encoding Columns
from feature_config import get_config
cfg = get_config("provider")

keep_features = cfg["keep_features"]
# hotencoding_columns = cfg['hotencoding_columns']
entity_id = cfg["entity_id"]

hotencoding_columns = [
    "GENDER",
    "METRO_RURAL",
    "RESERVATION_IND",
    "proc_cd_category",
    "patient_age_group_medicaid",
    "POS_DESC",
    "multi_dim_anomaly_class",
]

hotencoding_columns_file_path = f"{DATA_ROOT}/{file_title}_hot_encoding_columns_{version}.json"
with open(hotencoding_columns_file_path, "w") as f:
    json.dump(hotencoding_columns, f)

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

print(f"Training data: {train_df.shape[0]:,} rows, {train_df[provider_id].nunique():,} providers")
print(f"Date range: {service_date[in_window].min().date()} to {service_date[in_window].max().date()}")
print(f"Unique PROC_CD: {train_df['PROC_CD'].nunique():,}")
print(f"Unique DIAG_CD_1: {train_df['DIAG_CD_1'].nunique():,}")
print(f"Unique diag 1 - proc pairs: {train_df['diag_cd_1_proc_cd_pair'].nunique():,}")
if "NDC_CD" in train_df.columns:
    print(f"Unique NDC_CD: {train_df['NDC_CD'].nunique():,}")

# COMMAND ----------

# Feature Creation: Provider Level Aggregation
print("\nCreating provider-level features...")
artifacts = {}

provider_features, artifacts = create_provider_features_df(
    train_df, hotencoding_columns, DATA_ROOT, provider_id,
    mode="train", artifacts=artifacts
)

provider_features = create_procedure_code_features(
    train_df, provider_features, provider_id
)

if "provider_reference" not in artifacts:
    raise RuntimeError("score_helper.py in this project is the earlier version (no peer baselines). Copy the Dec 2026 score_helper.py next to it and rerun.")

# Unscaled values behind the features: peer group, lines, every rate and share, patient mix
provider_values = artifacts["provider_raw_values"]
provider_values_path = f"{RESULT_ROOT}/{file_title}_training_provider_values_{version}.csv"
os.makedirs(RESULT_ROOT, exist_ok=True)
provider_values.to_csv(provider_values_path, index=False)

print(f"Feature matrix: {provider_features.shape[0]} providers x {provider_features.shape[1] - 1} features")
print(f"Features: {[c for c in provider_features.columns if c != provider_id]}")
print(f"Unscaled values: {provider_values_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC Check 1: what is in the feature matrix
# MAGIC
# MAGIC Prints only; nothing is changed. Read:
# MAGIC - **Upstream features**: the list should name the z-score, policy-limit and rare-pair measures. If it is empty, the training files were not built with the current `analyze_patterns_for_overuse` and `create_a_modeling_file` notebooks.
# MAGIC - **Peer baselines**: a peer group with under 20 providers of enough lines borrows the spread of all providers; under 5, it is compared with all providers outright, so its members can rank high for their specialty alone. Provider types missing from `PEER_GROUPS` in `score_helper.py` show up here under their type code.
# MAGIC - **Spread table**: a feature where more than about 5% of fitted providers sit above 3 has a baseline that is too tight for it.

# COMMAND ----------

feature_names = [c for c in provider_features.columns if c != provider_id]
F = provider_features[feature_names].apply(pd.to_numeric, errors="coerce")
provider_lines = provider_values.set_index(provider_id)["lines"].reindex(provider_features[provider_id].astype(str)).to_numpy()
provider_peer_group = provider_values.set_index(provider_id)["peer_group"].reindex(provider_features[provider_id].astype(str)).to_numpy()
fit_rows = provider_lines >= MIN_FIT_LINES

print(f"Providers: {len(F):,}; with {MIN_FIT_LINES}+ lines (used to fit the models): {fit_rows.sum():,} ({fit_rows.mean():.0%}); "
      f"median lines {np.median(provider_lines):.0f}, largest {provider_lines.max():,.0f}")
print(f"Upstream features found in the training files: {artifacts.get('provider_upstream_features', [])}")
print(f"Category levels kept as their own feature: { {root: len(levels) for root, levels in artifacts.get('provider_kept_levels', {}).items()} }")

reference = artifacts["provider_reference"]
group_table = pd.DataFrame({
    "providers": pd.Series(provider_peer_group).value_counts(),
    f"with {MIN_FIT_LINES}+ lines": pd.Series(provider_peer_group[fit_rows]).value_counts(),
}).fillna(0).astype(int).sort_values("providers", ascending=False)
group_table["baseline"] = [reference["baseline_kind"].get(g, "median and spread of all providers") for g in group_table.index]
print("\nPeer groups:")
print(group_table.head(15).to_string())

constant = [c for c in feature_names if F.loc[fit_rows, c].nunique(dropna=False) <= 1]
print(f"\nFeatures with one value for every fitted provider: {constant}")
varying = [c for c in feature_names if c not in constant]
duplicated = F[varying].T.duplicated(keep=False)
print(f"Features identical to another feature: {list(duplicated[duplicated].index)}")

spread = pd.DataFrame({
    "std (fitted providers)": F[fit_rows].std(),
    "share above 3": (F[fit_rows] > 3).mean(),
    "share below -3": (F[fit_rows] < -3).mean(),
    "share beyond 4.5": (F[fit_rows].abs() > 4.5).mean(),
})
print("\nSpread of the features among fitted providers (1.0 = the peer spread). The 12 widest:")
print(spread.sort_values("share above 3", ascending=False).head(12).to_string(float_format="{:.3f}".format))

# COMMAND ----------

# Scaling: the features are already distances from the peer baseline, so the scaler saved here leaves them as they are.
# The scoring call (scale_features(..., mode="score", scaler=artifacts["scaler"])) does not change.
provider_features_scaled, scaler = scale_features(
    provider_features, provider_id, mode="train", already_scaled=True
)
artifacts["scaler"] = scaler
X_all = np.asarray(provider_features_scaled, dtype=float)
X_fit = X_all[fit_rows]

# Save feature names for scoring
expected_features = list(provider_features.columns)
expected_features_path = f"{DATA_ROOT}/expected_features_{file_title}_{version}.json"
with open(expected_features_path, "w") as f:
    json.dump(expected_features, f)

print(f"Feature names: {expected_features_path}")
print(f"Models will be fitted on {X_fit.shape[0]:,} providers x {X_fit.shape[1]} features; all {X_all.shape[0]:,} providers are scored")

# COMMAND ----------

# Model Training: 4 Unsupervised Models

def fit_bulk_kmeans(data, n_clusters, min_cluster_size, max_set_aside, random_state):
    """
    KMeans whose centroids describe the bulk of providers.

    Plain KMeans gives an isolated extreme provider its own centroid, so its distance to the nearest
    centroid is about zero and it looks ordinary. Here, clusters under `min_cluster_size` are treated
    as outliers: their providers are set aside and the centroids are refitted on the rest. The returned
    model is a normal KMeans, so scoring code (`kmeans.transform(...).min(axis=1)`) is unchanged.
    """
    n = len(data)
    keep = np.ones(n, dtype=bool)
    first_sizes = None
    for _ in range(10):
        model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit(data[keep])
        sizes = np.bincount(model.labels_, minlength=n_clusters)
        first_sizes = sizes if first_sizes is None else first_sizes
        small = np.isin(model.labels_, np.where(sizes < min_cluster_size)[0])
        if not small.any() or (~keep).sum() + small.sum() > max_set_aside * n:
            break
        keep[np.where(keep)[0][small]] = False
    return model, first_sizes, int((~keep).sum())


print("\n" + "=" * 60)
print("Training unsupervised anomaly detection models...")
print("=" * 60)

# --- Isolation Forest ---
print("\n[1/4] Training Isolation Forest...")
iso_forest = IsolationForest(
    n_estimators=500,
    max_samples="auto",
    max_features=0.9,
    contamination="auto",
    random_state=SEED,
)
iso_forest.fit(X_fit)
print(f"  Fitted on {X_fit.shape[0]} providers")

# --- One-Class SVM ---
print("[2/4] Training One-Class SVM...")
ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
ocsvm.fit(X_fit)
print(f"  Fitted on {X_fit.shape[0]} providers")

# --- KMeans ---
print("[3/4] Training KMeans...")
best_n = max(3, int(np.sqrt(len(X_fit))) // 2)
min_cluster_size = max(5, int(KMEANS_MIN_CLUSTER_SHARE * len(X_fit)))
kmeans, kmeans_first_sizes, kmeans_set_aside = fit_bulk_kmeans(
    X_fit, best_n, min_cluster_size, KMEANS_MAX_SET_ASIDE, SEED
)
print(f"  Fitted with {best_n} clusters; {kmeans_set_aside} providers in clusters under {min_cluster_size} members were set aside as outliers")
print(f"  Cluster sizes before setting aside: {sorted(kmeans_first_sizes.tolist())}")

# --- Autoencoder ---
print("[4/4] Training Autoencoder...")
tf.keras.utils.set_random_seed(SEED)
input_dim = X_fit.shape[1]

input_layer = Input(shape=(input_dim,))
encoder = Dense(AE_HIDDEN, kernel_regularizer=l2(0.001))(input_layer)
encoder = LeakyReLU(negative_slope=0.01)(encoder)
bottleneck = Dense(AE_BOTTLENECK, activation="linear", name="bottleneck")(encoder)
decoder = Dense(AE_HIDDEN, kernel_regularizer=l2(0.001))(bottleneck)
decoder = LeakyReLU(negative_slope=0.01)(decoder)
decoder = Dense(input_dim, activation="linear")(decoder)

autoencoder = Model(inputs=input_layer, outputs=decoder)
autoencoder.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0008), loss="mae")

# validation_split takes the LAST 20% of rows, so the rows are put in random order first
ae_rows = X_fit[np.random.default_rng(SEED).permutation(len(X_fit))].astype("float32")
early_stopping = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
history = autoencoder.fit(
    ae_rows, ae_rows,
    epochs=100, batch_size=16, validation_split=0.2,
    callbacks=[early_stopping], verbose=0,
)
print(f"  AE trained. Input dim: {input_dim}; {autoencoder.count_params():,} weights for {len(X_fit):,} providers; {len(history.history['loss'])} epochs; "
      f"loss {history.history['loss'][-1]:.3f}, validation loss {min(history.history['val_loss']):.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC Check 2: what the trained models key on
# MAGIC
# MAGIC Scores for every provider in the training window (higher is more unusual). Read:
# MAGIC - **Size**: the top 5% should not be mostly the largest providers, nor mostly providers under `MIN_FIT_LINES` lines.
# MAGIC - **Agreement**: models that agree above about 0.9 are close to one model counted several times.
# MAGIC - **Size bands**: from `MIN_FIT_LINES` lines up, the typical distance should be about level from band to band. If it climbs steadily with size, small providers are discounted too much: lower `SHRINK_LINES` in `score_helper.py`. If it falls, raise it.
# MAGIC - **Features behind the top 5%**: the feature with the largest distance from the peer baseline for each top provider. One feature or one place of service dominating the list is worth a look.
# MAGIC - **The top 15 table**: each provider's three largest distances, with the unscaled value and the peer median.

# COMMAND ----------

def model_scores(X):
    return pd.DataFrame({
        "Isolation Forest": -iso_forest.score_samples(X),
        "One-Class SVM": -ocsvm.score_samples(X),
        "KMeans": kmeans.transform(X).min(axis=1),
        "Autoencoder": np.mean(np.abs(autoencoder.predict(X.astype("float32"), verbose=0) - X), axis=1),
    })


fit_scores = model_scores(X_fit)          # saved: at scoring, a provider's score can be read as a percentile of these
training_scores = model_scores(X_all)
for name in fit_scores:
    training_scores[f"{name} pct"] = np.searchsorted(np.sort(fit_scores[name].to_numpy()), training_scores[name].to_numpy(), side="right") / len(fit_scores)
training_scores["Average rank"] = training_scores[[f"{name} pct" for name in fit_scores]].mean(axis=1)

n_top = max(1, int(TOP_SHARE * len(training_scores)))
small = provider_lines < MIN_FIT_LINES
log_lines = pd.Series(np.log1p(provider_lines))
profile = {}
for name in list(fit_scores) + ["Average rank"]:
    top = np.argsort(-training_scores[name].to_numpy())[:n_top]
    profile[name] = {
        f"top {TOP_SHARE:.0%}: under {MIN_FIT_LINES} lines": f"{small[top].mean():.0%}",
        f"top {TOP_SHARE:.0%}: median lines": f"{np.median(provider_lines[top]):,.0f}",
        f"score vs size among {MIN_FIT_LINES}+ line providers (rank correlation)": f"{training_scores.loc[fit_rows, name].corr(log_lines[fit_rows], method='spearman'):+.2f}",
    }
print(f"All providers: {small.mean():.0%} under {MIN_FIT_LINES} lines, median {np.median(provider_lines):,.0f} lines; "
      f"providers with {MIN_FIT_LINES}+ lines: median {np.median(provider_lines[fit_rows]):,.0f} lines. Top {TOP_SHARE:.0%} = {n_top} providers.")
print(pd.DataFrame(profile).to_string())

print("\nAgreement between models (rank correlation):")
print(training_scores[list(fit_scores)].corr(method="spearman").to_string(float_format="{:.2f}".format))

top_overall = np.argsort(-training_scores["Average rank"].to_numpy())[:n_top]
names = np.asarray(feature_names)
largest_feature = pd.Series(names[np.abs(X_all[top_overall]).argmax(axis=1)])
print(f"\nFeature with the largest distance from the peer baseline, for each of the top {n_top} providers by average rank (top 10):")
print(largest_feature.value_counts().head(10).to_string())
top_groups = pd.Series(provider_peer_group[top_overall]).value_counts()
fitted_groups = pd.Series(provider_peer_group[fit_rows]).value_counts()
print(f"\nPeer group of the top providers (all groups together: {n_top / fit_rows.sum():.0%} of fitted providers):")
print(pd.DataFrame({"in the top": top_groups, "as a share of the group's fitted providers": top_groups / fitted_groups.reindex(top_groups.index)})
      .head(8).to_string(float_format="{:.0%}".format))

in_top = np.zeros(len(provider_lines), dtype=bool)
in_top[top_overall] = True
by_band = pd.DataFrame({
    "lines": pd.cut(provider_lines, [0, MIN_FIT_LINES - 1, 99, 299, 999, np.inf],
                    labels=[f"under {MIN_FIT_LINES}", f"{MIN_FIT_LINES} to 99", "100 to 299", "300 to 999", "1,000+"]),
    "distance": np.sqrt((X_all ** 2).mean(axis=1)),
    "top": in_top,
}).groupby("lines", observed=True)
print("\nSize bands:")
print(pd.DataFrame({"providers": by_band.size(), "typical distance (median)": by_band["distance"].median(),
                    f"share in the top {TOP_SHARE:.0%}": by_band["top"].mean()}).to_string(float_format="{:.2f}".format))

values_by_id = provider_values.set_index(provider_id)
peer_median = provider_values[fit_rows].groupby("peer_group")[[c for c in feature_names if c in provider_values]].median()
rows = []
for row in top_overall[:15]:
    pid_value = provider_features[provider_id].iloc[row]
    group = provider_peer_group[row]
    reasons = []
    for j in np.argsort(-np.abs(X_all[row]))[:3]:
        feature = names[j]
        median = peer_median.loc[group, feature] if group in peer_median.index and feature in peer_median else np.nan
        reasons.append(f"{feature} {values_by_id.loc[pid_value, feature]:.3g} (peers {median:.3g}; {X_all[row, j]:+.1f})")
    rows.append({provider_id: pid_value, "peer group": group, "lines": int(provider_lines[row]), "largest distances": " | ".join(reasons)})
print("\nTop 15 providers by average rank: value (peer median; distance)")
print(pd.DataFrame(rows).to_string(index=False))

second_forest = IsolationForest(n_estimators=500, max_samples="auto", max_features=0.9, contamination="auto", random_state=SEED + 1).fit(X_fit)
second_scores = -second_forest.score_samples(X_all)
first_top = set(np.argsort(-training_scores["Isolation Forest"].to_numpy())[:n_top])
print(f"\nIsolation Forest with another seed: rank correlation {training_scores['Isolation Forest'].corr(pd.Series(second_scores), method='spearman'):.2f}, "
      f"top {TOP_SHARE:.0%} overlap {len(first_top & set(np.argsort(-second_scores)[:n_top])) / n_top:.0%}")

training_scores.insert(0, provider_id, provider_features[provider_id].to_numpy())
training_scores.insert(1, "peer_group", provider_peer_group)
training_scores.insert(2, "lines", provider_lines)
training_scores_path = f"{RESULT_ROOT}/{file_title}_training_scores_{version}.csv"
training_scores.to_csv(training_scores_path, index=False)
print(f"Training-window scores: {training_scores_path}")

# COMMAND ----------

# Save All Artifacts
os.makedirs(MODEL_ROOT, exist_ok=True)

print("\n" + "=" * 60)
print("Saving models and artifacts...")
print("=" * 60)

# Build model bundle
model_bundle = {
    "iso_forest": iso_forest,
    "autoencoder": autoencoder,
    "ocsvm": ocsvm,
    "kmeans": kmeans,
    "ae_architecture": {
        "input_dim": input_dim,
        "layers": [AE_HIDDEN, AE_BOTTLENECK, AE_HIDDEN],
        "regularization": "l2(0.001)",
        "activation": "LeakyReLU(0.01)",
        "optimizer_lr": 0.0008,
    },
    # Scores of the providers the models were fitted on (higher = more unusual), to read scoring-run scores as percentiles
    "training_score_reference": fit_scores,
    "min_fit_lines": MIN_FIT_LINES,
}

ARTIFACT_PATH = f"{MODEL_ROOT}/{file_title}_pipeline_artifacts_{version}.pkl"
full_artifacts = {**artifacts, **model_bundle}
save_artifacts(full_artifacts, ARTIFACT_PATH)

joblib.dump(iso_forest, f"{MODEL_ROOT}/{file_title}_iso_forest_{version}.pkl")
joblib.dump(autoencoder, f"{MODEL_ROOT}/{file_title}_autoencoder_{version}.pkl")
joblib.dump(ocsvm, f"{MODEL_ROOT}/{file_title}_ocsvm_{version}.pkl")
joblib.dump(kmeans, f"{MODEL_ROOT}/{file_title}_kmeans_{version}.pkl")

print(f"\nFull artifacts (encoders + models): {ARTIFACT_PATH}")
print(f"Features:         expected_features_{file_title}_{version}.json")
print(f"Isolation Forest: {file_title}_iso_forest_{version}.pkl")
print(f"Autoencoder:      {file_title}_autoencoder_{version}.pkl")
print(f"One-Class SVM:    {file_title}_ocsvm_{version}.pkl")
print(f"KMeans:           {file_title}_kmeans_{version}.pkl")
print("=" * 60)

print(f"\nTraining complete! Artifacts saved to: {ARTIFACT_PATH}")
print(f"Features saved to: {expected_features_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC **To score new BH professional counseling data**
# MAGIC
# MAGIC The calls are the same as before:
# MAGIC 1. Load artifacts: `artifacts = load_artifacts(ARTIFACT_PATH)`
# MAGIC 2. Create features: `new_features = create_provider_features_df(new_df, hotencoding_columns, DATA_ROOT, provider_id, mode='score', artifacts=artifacts)`
# MAGIC 3. Scale: `new_scaled, _ = scale_features(new_features, provider_id, mode='score', scaler=artifacts['scaler'])`
# MAGIC 4. Score:
# MAGIC    - IF: `iso_score = artifacts['iso_forest'].score_samples(new_scaled)`
# MAGIC    - AE: `ae_error = np.mean(np.abs(artifacts['autoencoder'].predict(new_scaled) - new_scaled), axis=1)`
# MAGIC    - OCSVM: `ocsvm_score = artifacts['ocsvm'].score_samples(new_scaled)`
# MAGIC    - KMeans: `dist = np.min(artifacts['kmeans'].transform(new_scaled), axis=1)`
# MAGIC
# MAGIC Notes:
# MAGIC - Read the scoring files with the same text columns as here (`dtype={c: str for c in TEXT_COLS}`), and build them with the same upstream notebooks as the training files. The helper prints a warning when the z-score, policy or rare-pair columns are missing.
# MAGIC - After step 2, `artifacts['provider_raw_values']` holds the unscaled values for the providers being scored (peer group, lines, every rate and share, patient mix): save it next to the scores for the notes.
# MAGIC - `artifacts['training_score_reference']` holds the training scores (higher = more unusual; IF and OCSVM negated). A scoring-run score can be read as a percentile of that column, which stays comparable from run to run.
# MAGIC - Providers with few lines are pulled toward their peer baseline, so they score low unless they are far out. That is intended.
# MAGIC - LOF is re-fitted on each scoring run, so its reference group is the providers being scored, not the training period. `LocalOutlierFactor(novelty=True)` can be fitted here and saved if it should use the training period like the other models. The ensemble weighting (IF 0.6 + LOF 0.4) is computed at scoring time.
