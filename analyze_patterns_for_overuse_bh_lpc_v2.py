# Databricks notebook source
# MAGIC %md
# MAGIC # Overuse Pattern Analysis
# MAGIC
# MAGIC Proportion-based z-scores across billing dimensions (quantity, procedure code, diagnosis, modifiers) flag providers whose billing mix departs from their peers; claim-line z-scores flag lines with unusual quantities.
# MAGIC
# MAGIC **Peers** are the other providers in the same peer group (mapped from SProv_Type) with at least `minimum_visit` lines in the comparison group. A provider is never part of its own baseline.
# MAGIC
# MAGIC Each share is scored one of two ways (column `ScoreBasis` in the outlier files):
# MAGIC - **peers who bill it**: at least `min_providers_per_code` peers bill the code. The provider's share is compared with the shares of those peers. Specializing in a code that other specialists also bill heavily is not an outlier.
# MAGIC - **rare among peers**: fewer peers than that bill it, so there is no peer spread to measure against. It gets the top score only when it is at least `rare_min_share` of the provider's lines, that share is at least `rare_min_ratio` times the average share of the peers who do bill it, and the group has at least `rare_min_peers` peers. Otherwise it gets no score: a few peers who lean on the code as much as the provider does are a small specialty, not an outlier. Used for procedure codes, quantities and modifiers; not for diagnoses.
# MAGIC
# MAGIC Each scoring call prints how many rows it scored and flagged, and the flagged providers by peer group. A peer group where most scored providers are flagged is probably mixing specialties.
# MAGIC
# MAGIC Output files and column names are unchanged from the previous version; the outlier files and the provider summary gain excess-lines and excess-paid columns.

# COMMAND ----------

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="threadpoolctl")

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.max_rows", 200)  # None would print every row of a large frame
pd.options.display.float_format = "{:.2f}".format

# COMMAND ----------

ROOT = "sedo.senou@azahcccs.gov"
workspace_path = dbutils.entry_point.getDbutils().notebook().getContext().notebookPath().get()
local_path = Path("/Workspace") / workspace_path.lstrip("/")
project = (local_path.parent.parent.parent / "data" / "project.txt").read_text().strip()
prefix = Path(f"/Workspace/Users/{ROOT}/Projects/{project}/data/prefix.txt").read_text().strip()

# COMMAND ----------

# ---- Configuration ----
outlier_threshold = 2.99
start_date = "2024-11-01"
provider_id = "SProv_ID"
minimum_visit = 30          # lines a provider needs in the comparison group to be scored and to count as a peer
min_providers_per_code = 5  # eligible peers needed in the group (peers who never bill the code count)
min_code_count = 5          # lines a provider needs with a code before its share is scored
min_std = 0.02              # floor on the peer spread: a share under about 6 points above the peer mean cannot flag
rare_min_share = 0.10       # a code too few peers bill to measure a spread is scored only at this share of the provider's lines or more
rare_min_ratio = 5          # and only when that share is at least this many times the average share of the peers who do bill it
rare_min_peers = 10         # and only against at least this many peers
zscore_cap = 10.0           # winsorize z-scores to [-cap, cap]; classes use the raw score
DIAG_COL = "DIAG_CD_1"      # "diag_root_1" compares diagnosis families instead of exact codes

DATA_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/data"

# Providers are compared only with providers who bill a similar service mix. Review with the SME;
# a type missing from this map is its own group.
PEER_GROUPS = {
    "85": "therapist", "86": "therapist", "87": "therapist",
    "A4": "substance use counselor",
    "11": "psychologist",
    "08": "prescriber", "31": "prescriber", "19": "prescriber", "CN": "prescriber",
    "BC": "behavior analyst",
    "A6": "agency",
}

zscore_thresholds = {
    "Extreme Low Underuse":           (-float("inf"), -20),
    "Very Low Underuse":              (-20, -10),
    "Slightly Below Average Underuse": (-10, -2),
    "Normal":                         (-2, 1),
    "Mild Anomaly":                   (1, 3),
    "Anomaly":                        (3, 10),
    "Rare Anomaly":                   (10, 20),
    "Extreme Anomaly":                (20, float("inf")),
}

# Code columns stay text: inferring numbers drops leading zeros (SProv_ID 000078 -> 78)
TEXT_COLS = [
    "SProv_ID", "BProv_ID", "SProv_Type", "BProv_Type", "SProv_Loc_Cd", "BProv_Loc_Cd",
    "PROC_CD", "DIAG_CD_1", "DIAG_CD_2", "DIAG_CD_3", "DIAG_CD_4",
    "diag_root_1", "diag_root_2", "diag_root_3", "diag_root_4",
    "PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4",
    "CLM_TYP", "FORM_TYP", "RESERVATION_IND", "MEMBER_GEO_COUNTY_CODE",
]

# COMMAND ----------

def classify_zscore(z):
    """Class from the raw (uncapped) score, so every tier can occur. NaN means the line was not scored."""
    edges = [low for low, _ in zscore_thresholds.values()] + [float("inf")]
    classes = pd.cut(z, bins=edges, labels=list(zscore_thresholds), right=False).astype(object)
    return classes.where(z.notna(), "Not Scored")


def line_quantity_zscore(df, keys):
    """Raw z of each line's QUANTITY_PAID within `keys`; 0 when every line in the group has the same quantity."""
    g = df.groupby(keys, dropna=False)["QUANTITY_PAID"]
    mean, std = g.transform("mean"), g.transform("std")
    return pd.Series(np.where(std == 0, 0.0, (df["QUANTITY_PAID"] - mean) / std), index=df.index)


def compute_proportion_zscore(
    df,
    code_col,
    score_name,
    provider_id="SProv_ID",
    category_col="proc_cd_category",
    peer_col="peer_group",
    minimum_visit=30,
    min_providers_per_code=5,
    min_code_count=5,
    min_std=0.02,
    rare_min_share=0.10,
    rare_min_ratio=5,
    rare_min_peers=10,
    zscore_cap=10.0,
    outlier_threshold=2.99,
):
    """
    For each peer group and category: what share of provider X's lines use code Y, and is that unusual
    next to the other providers in the group?

    Peers: the OTHER providers in the peer group with at least `minimum_visit` lines in the category.
    The provider itself is left out of its own baseline, and smaller providers are neither scored nor
    counted as peers (their shares swing between 0 and 1).

    Two cases:
      peers who bill it   at least `min_providers_per_code` peers bill Y: z = (share - their mean share) / their spread,
                          with the spread floored at `min_std`. Peers who never bill Y are not counted as zeros:
                          that would make every ordinary user of a code few peers bill look extreme.
      rare among peers    fewer peers bill Y, so there is no spread to measure against. Scored `zscore_cap` when
                          Y is at least `rare_min_share` of the provider's lines, that share is at least
                          `rare_min_ratio` times the average share of the peers who do bill Y (any share
                          qualifies when none does), and the group has at least `rare_min_peers` peers.
                          Otherwise not scored: a few peers who lean on Y as much as the provider does are a
                          small specialty, not an outlier. `rare_min_share=None` turns this case off.

    Returns:
        all_providers_df  one row per provider x code: share, peer baseline, score, ScoreBasis,
                          lines above the peer share and the amount paid on them
        outliers_df       rows with score > outlier_threshold
    """
    keys = [peer_col, category_col]
    prov_keys = keys + [provider_id]

    totals = (
        df.groupby(prov_keys)
        .agg(TotalVisits=("PMT_AMT", "size"), TotalAmountPaid=("PMT_AMT", "sum"))  # TotalVisits counts claim lines
        .reset_index()
    )
    counts = (
        df.groupby(prov_keys + [code_col])
        .agg(CodeCount=("PMT_AMT", "size"), CodePaid=("PMT_AMT", "sum"))
        .reset_index()
        .merge(totals, on=prov_keys)
    )
    counts["Proportion"] = counts["CodeCount"] / counts["TotalVisits"]

    # Group totals over eligible providers; the provider's own share is subtracted below
    n_eligible = totals[totals["TotalVisits"] >= minimum_visit].groupby(keys).size().rename("n_eligible").reset_index()
    users = (
        counts[counts["TotalVisits"] >= minimum_visit]
        .assign(Proportion_sq=lambda d: d["Proportion"] ** 2)
        .groupby(keys + [code_col])
        .agg(n_users=("Proportion", "size"), sum_p=("Proportion", "sum"), sum_p2=("Proportion_sq", "sum"))
        .reset_index()
    )
    counts = counts.merge(n_eligible, on=keys, how="left").merge(users, on=keys + [code_col], how="left")
    group_cols = ["n_eligible", "n_users", "sum_p", "sum_p2"]
    counts[group_cols] = counts[group_cols].fillna(0)

    own = (counts["TotalVisits"] >= minimum_visit).astype(int)
    share = counts["Proportion"]
    n_peers = counts["n_eligible"] - own              # other eligible providers in the group
    n_users = counts["n_users"] - own                 # of those, the ones who bill this code
    sum_others = counts["sum_p"] - own * share
    sum_sq_others = counts["sum_p2"] - own * share ** 2
    mean_users = sum_others / n_users.where(n_users > 0)
    var_users = (sum_sq_others - n_users * mean_users ** 2) / (n_users - 1).where(n_users > 1)
    std_users = np.sqrt(var_users.clip(lower=0))

    scorable = (own == 1) & (counts["CodeCount"] >= min_code_count) & (n_peers >= min_providers_per_code)
    common = scorable & (n_users >= min_providers_per_code)
    far_above_users = (n_peers >= rare_min_peers) & (share >= rare_min_ratio * mean_users.fillna(0))
    rare = scorable & ~common & far_above_users & (share >= (rare_min_share if rare_min_share is not None else np.inf))

    counts[score_name] = np.nan
    counts.loc[common, score_name] = ((share - mean_users) / std_users.clip(lower=min_std))[common]
    counts.loc[rare, score_name] = zscore_cap
    counts[score_name] = counts[score_name].clip(-zscore_cap, zscore_cap)
    counts["ScoreBasis"] = np.select([common, rare], ["peers who bill it", "rare among peers"], "not scored")

    # Baseline shown next to the score: peers who bill it, or (for a rare code) all peers, most of whom bill none
    enough_users = n_users >= min_providers_per_code
    counts["AvgProportion"] = mean_users.where(enough_users, sum_others / n_peers.where(n_peers > 0))
    counts["StdProportion"] = std_users.where(enough_users)
    counts["n_providers"] = n_users
    counts["n_peers"] = n_peers

    # Lines above the peer share and the amount paid on them. An upper bound on exposure:
    # most of those lines would have been billed as something else, not dropped.
    counts["ExcessLines"] = ((share - counts["AvgProportion"]) * counts["TotalVisits"]).clip(lower=0)
    counts["ExcessPaid"] = counts["ExcessLines"] * counts["CodePaid"] / counts["CodeCount"]

    counts["SProv_Name"] = counts[provider_id].map(df.groupby(provider_id)["SProv_Name"].first())
    counts = counts[[
        provider_id, "SProv_Name", code_col, "CodeCount", "TotalVisits", "TotalAmountPaid", "Proportion",
        "AvgProportion", "StdProportion", "n_providers", score_name, "ScoreBasis", category_col, peer_col, "n_peers",
        "CodePaid", "ExcessLines", "ExcessPaid",
    ]]
    outliers = counts[counts[score_name] > outlier_threshold].sort_values([provider_id, score_name], ascending=[True, False])

    # Calibration check: a healthy run flags a few percent of scored rows, not most of them
    scored = counts[score_name].notna().sum()
    by_basis = outliers["ScoreBasis"].value_counts()
    print(f"  {score_name}: scored {scored:,} provider x code rows; flagged {len(outliers):,} ({len(outliers) / max(scored, 1):.1%}) "
          f"= {by_basis.get('peers who bill it', 0):,} above peers who bill it + {by_basis.get('rare among peers', 0):,} rare among peers; "
          f"{outliers[provider_id].nunique():,} providers")
    scored_by_group = counts[counts[score_name].notna()].groupby(peer_col)[provider_id].nunique()
    flagged_by_group = outliers.groupby(peer_col)[provider_id].nunique()
    print("    providers flagged / scored, by peer group: "
          + "; ".join(f"{g} {flagged_by_group.get(g, 0):,}/{n:,}" for g, n in scored_by_group.items()))
    return counts, outliers

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Data

# COMMAND ----------

file_path = f"{DATA_ROOT}/{prefix}_data.csv.gz"
df_all = pd.read_csv(file_path, compression="gzip", low_memory=False, dtype={c: str for c in TEXT_COLS})
df = df_all[pd.to_datetime(df_all["SRV_BEG_CALENDAR_KEY"]) >= pd.Timestamp(start_date)].copy()

# COMMAND ----------

df["PROC_CD"] = df["PROC_CD"].str.strip()
df["DIAG_CD_1"] = df["DIAG_CD_1"].fillna("0")
mod_cols = ["PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4"]
df[mod_cols] = df[mod_cols].fillna("0")
df["proc_mod_grouped"] = [",".join(sorted(mods, reverse=True)) for mods in df[mod_cols].to_numpy()]

# One peer group per provider, from the provider's most common type
provider_type = df.groupby(provider_id)["SProv_Type"].agg(lambda s: s.mode().iat[0])
df["peer_group"] = df[provider_id].map(provider_type.map(PEER_GROUPS).fillna(provider_type))

category_of_code = df.drop_duplicates("PROC_CD").set_index("PROC_CD")["proc_cd_category"]

print(f"Loaded {len(df):,} claims from {df[provider_id].nunique():,} providers")
providers_per_group = df.groupby("peer_group")[provider_id].nunique().rename("providers")
print(providers_per_group.to_string())
too_small = providers_per_group[providers_per_group <= min_providers_per_code]
if len(too_small):
    print(f"Peer groups too small to score (review these providers directly): {', '.join(too_small.index)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Proportion Analysis
# MAGIC
# MAGIC a. Quantity billed, given procedure code
# MAGIC
# MAGIC Compared within each procedure code (units mean different things across codes: a session, 15 minutes, a day). A quantity at or below the peer median cannot signal overuse, so its score is capped at 0.

# COMMAND ----------

df_all_providers_qty, _ = compute_proportion_zscore(
    df, code_col="QUANTITY_PAID", score_name="qtyproportionzscore", category_col="PROC_CD",
    provider_id=provider_id, minimum_visit=minimum_visit, min_providers_per_code=min_providers_per_code,
    min_code_count=min_code_count, min_std=min_std, rare_min_share=rare_min_share,
    rare_min_ratio=rare_min_ratio, rare_min_peers=rare_min_peers,
    zscore_cap=zscore_cap, outlier_threshold=outlier_threshold,
)

# Peer median quantity per code: median of provider medians, so one large provider cannot move it
provider_median_qty = df.groupby(["peer_group", "PROC_CD", provider_id])["QUANTITY_PAID"].median()
peer_median_qty = provider_median_qty.groupby(level=["peer_group", "PROC_CD"]).median().rename("peer_median_qty")
df_all_providers_qty = df_all_providers_qty.merge(peer_median_qty.reset_index(), on=["peer_group", "PROC_CD"], how="left")

low_qty = df_all_providers_qty["QUANTITY_PAID"] <= df_all_providers_qty["peer_median_qty"]
df_all_providers_qty["qtyproportionzscore"] = df_all_providers_qty["qtyproportionzscore"].mask(
    low_qty, df_all_providers_qty["qtyproportionzscore"].clip(upper=0)
)
df_all_providers_qty.loc[low_qty, ["ExcessLines", "ExcessPaid"]] = 0
df_all_providers_qty["proc_cd_category"] = df_all_providers_qty["PROC_CD"].map(category_of_code)

qty_outliers = df_all_providers_qty[df_all_providers_qty["qtyproportionzscore"] > outlier_threshold].sort_values(
    [provider_id, "qtyproportionzscore"], ascending=[True, False]
)
qty_outliers.to_csv(f"{DATA_ROOT}/{prefix}_qty_proportion_outliers.csv", index=False)

# Quantity list per provider (for SME investigation)
qty_list = (
    df.dropna(subset=["QUANTITY_PAID"])
    .groupby(provider_id)["QUANTITY_PAID"]
    .apply(lambda x: sorted({int(q) for q in x}, reverse=True))
    .reset_index(name="quantity_paid_list")
)
df_all_providers_qty.merge(qty_list, on=provider_id).to_csv(
    f"{DATA_ROOT}/{prefix}_provider_qty_anomaly_and_qty_list.csv", index=False
)

print(f"Qty outliers: {len(qty_outliers):,} (after setting aside quantities at or below the peer median)")

# COMMAND ----------

# MAGIC %md
# MAGIC b. Procedure code
# MAGIC
# MAGIC Share of all the provider's lines (not within category), as before.

# COMMAND ----------

provider_proccode_counts, _ = compute_proportion_zscore(
    df.assign(all_lines="all"), code_col="PROC_CD", score_name="proccodeproportionzscore", category_col="all_lines",
    provider_id=provider_id, minimum_visit=minimum_visit, min_providers_per_code=min_providers_per_code,
    min_code_count=min_code_count, min_std=min_std, rare_min_share=rare_min_share,
    rare_min_ratio=rare_min_ratio, rare_min_peers=rare_min_peers,
    zscore_cap=zscore_cap, outlier_threshold=outlier_threshold,
)
provider_proccode_counts = (
    provider_proccode_counts.drop(columns="all_lines")
    .assign(proc_cd_category=lambda d: d["PROC_CD"].map(category_of_code))
    .rename(columns={
        "CodeCount": "ProccodeCount", "Proportion": "ProccodeProportion",
        "AvgProportion": "AvgProccodeProportion", "StdProportion": "StdDevProccodeProportion",
    })
)

proccode_outliers = provider_proccode_counts[provider_proccode_counts["proccodeproportionzscore"] > outlier_threshold]
proccode_outliers.to_csv(f"{DATA_ROOT}/{prefix}_proccode_proportion_outliers.csv", index=False)

print(f"Proc code outliers: {len(proccode_outliers):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC c. Diagnosis codes, given procedure code group

# COMMAND ----------

# No "rare among peers" score for diagnoses: there are thousands of codes, so a diagnosis few peers use is
# ordinary (coding detail, patient mix). Unusual diagnosis and procedure pairings are scored in
# create_a_modeling_file (primary_pair_rare), with stricter rules.
df_all_providers_diag, diag_outliers = compute_proportion_zscore(
    df, code_col=DIAG_COL, score_name="diagcodeproportionzscore",
    provider_id=provider_id, minimum_visit=minimum_visit, min_providers_per_code=min_providers_per_code,
    min_code_count=min_code_count, min_std=min_std, rare_min_share=None,
    zscore_cap=zscore_cap, outlier_threshold=outlier_threshold,
)
diag_outliers.to_csv(f"{DATA_ROOT}/{prefix}_diagcode_proportion_outliers.csv", index=False)

print(f"Diag code outliers: {len(diag_outliers):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC d. Modifiers, given procedure code group

# COMMAND ----------

df_all_providers_modifiers, mod_outliers = compute_proportion_zscore(
    df, code_col="proc_mod_grouped", score_name="modcodeproportionzscore",
    provider_id=provider_id, minimum_visit=minimum_visit, min_providers_per_code=min_providers_per_code,
    min_code_count=min_code_count, min_std=min_std, rare_min_share=rare_min_share,
    rare_min_ratio=rare_min_ratio, rare_min_peers=rare_min_peers,
    zscore_cap=zscore_cap, outlier_threshold=outlier_threshold,
)
mod_outliers.to_csv(f"{DATA_ROOT}/{prefix}_modcode_proportion_outliers.csv", index=False)

print(f"Modifier outliers: {len(mod_outliers):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC Flag rates by peer group and provider type
# MAGIC
# MAGIC Providers flagged / providers scored in each dimension (quantity after quantities at or below the peer median are set aside; the line printed by the quantity scoring call is before that step). A provider type flagged far more often than the rest of its peer group probably belongs in its own group.

# COMMAND ----------

score_tables = {
    "quantity": (df_all_providers_qty, "qtyproportionzscore"),
    "procedure": (provider_proccode_counts, "proccodeproportionzscore"),
    "diagnosis": (df_all_providers_diag, "diagcodeproportionzscore"),
    "modifier": (df_all_providers_modifiers, "modcodeproportionzscore"),
}
provider_groups = pd.DataFrame({"peer_group": df.groupby(provider_id)["peer_group"].first(), "SProv_Type": provider_type})
group_keys = ["peer_group", "SProv_Type"]
flag_rates = provider_groups.groupby(group_keys).size().rename("providers").to_frame()
for name, (table, score) in score_tables.items():
    scored = provider_groups.loc[table.loc[table[score].notna(), provider_id].unique()].groupby(group_keys).size()
    flagged = provider_groups.loc[table.loc[table[score] > outlier_threshold, provider_id].unique()].groupby(group_keys).size()
    flag_rates[name] = (
        flagged.reindex(flag_rates.index, fill_value=0).astype(str) + "/" + scored.reindex(flag_rates.index, fill_value=0).astype(str)
    )
print("Providers flagged / scored, by peer group and provider type:")
print(flag_rates.to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Reservation Benchmarking
# MAGIC
# MAGIC Claim-line z of QUANTITY_PAID within RESERVATION_IND x PROC_CD (two groups, Y and N; not a geographic region).

# COMMAND ----------

regional_benchmark = (
    df.groupby(["RESERVATION_IND", "PROC_CD"], dropna=False)["QUANTITY_PAID"]
    .mean().reset_index(name="regional_avg_quantity")
)
df = df.merge(regional_benchmark, on=["RESERVATION_IND", "PROC_CD"], how="left")

raw_z = line_quantity_zscore(df, ["RESERVATION_IND", "PROC_CD"])
df["reservation_qty_zscore"] = raw_z.clip(-zscore_cap, zscore_cap)
df["reservation_zscore_class"] = classify_zscore(raw_z)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Provider Size / Volume Benchmarking
# MAGIC
# MAGIC Size tiers come from distinct members per provider, cut over providers (one value each). Tiering on total units would place unit padders with other high-unit providers and hide the padding.

# COMMAND ----------

provider_volume = df.groupby(provider_id)["QUANTITY_PAID"].sum().reset_index(name="provider_total_quantity")
df = df.merge(provider_volume, on=provider_id, how="left")

provider_members = df.groupby(provider_id)["MEMBER_KEY"].nunique()
_, bins = pd.qcut(provider_members, q=8, retbins=True, duplicates="drop")
num_bins = len(bins) - 1
labels = ["Very Low", "Low", "Medium Low", "Medium", "Medium High", "High", "Very High", "Extremely High"][:num_bins]
provider_tier = pd.cut(provider_members, bins=bins, labels=labels, include_lowest=True).astype(object)
df["volume_category"] = df[provider_id].map(provider_tier)

volume_benchmark = df.groupby(["volume_category", "PROC_CD"])["QUANTITY_PAID"].mean().reset_index(name="volume_avg_quantity")
df = df.merge(volume_benchmark, on=["volume_category", "PROC_CD"], how="left")

# Z-score within volume tier + procedure (compare to similarly sized providers)
raw_z = line_quantity_zscore(df, ["volume_category", "PROC_CD"])
df["procedure_volume_zscore"] = raw_z.clip(-zscore_cap, zscore_cap)
df["procedure_volume_zscore_class"] = classify_zscore(raw_z)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Global Frequency and Utilization Analysis

# COMMAND ----------

global_procedure_avg = df.groupby("PROC_CD")["QUANTITY_PAID"].mean().reset_index(name="global_avg_quantity")
df = df.merge(global_procedure_avg, on="PROC_CD", how="left")

raw_z = line_quantity_zscore(df, ["PROC_CD"])
df["global_procedure_zscore"] = raw_z.clip(-zscore_cap, zscore_cap)

# Procedure popularity (what % of all claims use this code)
procedure_popularity = df["PROC_CD"].value_counts(normalize=True).reset_index()
procedure_popularity.columns = ["PROC_CD", "popularity"]
df = df.merge(procedure_popularity, on="PROC_CD", how="left")

df["global_procedure_zscore_class"] = classify_zscore(raw_z)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Combine Statistics

# COMMAND ----------

df_statistics = df[[
    provider_id, "PROC_CD", "proc_cd_category", "reservation_qty_zscore",
    "procedure_volume_zscore", "global_procedure_zscore_class",
    "proc_mod_grouped", "QUANTITY_PAID", "DIAG_CD_1",
    *([DIAG_COL] if DIAG_COL != "DIAG_CD_1" else []),
]].copy()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Final Dataset for Training Model

# COMMAND ----------

# One row per merge key by construction; validate="m:1" below fails loudly if that ever breaks
proccode_merge = provider_proccode_counts[[provider_id, "PROC_CD", "proccodeproportionzscore", "proc_cd_category"]]
mod_merge = df_all_providers_modifiers[[provider_id, "modcodeproportionzscore", "proc_cd_category", "proc_mod_grouped"]]
qty_merge = df_all_providers_qty[[provider_id, "QUANTITY_PAID", "qtyproportionzscore", "PROC_CD"]]
diag_merge = df_all_providers_diag[[provider_id, DIAG_COL, "diagcodeproportionzscore", "proc_cd_category"]]

proccode_keys = [provider_id, "PROC_CD", "proc_cd_category"]
mod_keys = [provider_id, "proc_mod_grouped", "proc_cd_category"]
qty_keys = [provider_id, "QUANTITY_PAID", "PROC_CD"]
diag_keys = [provider_id, DIAG_COL, "proc_cd_category"]

# COMMAND ----------

df_merged = (
    df.merge(proccode_merge, on=proccode_keys, how="left", validate="m:1")
    .merge(mod_merge, on=mod_keys, how="left", validate="m:1")
    .merge(qty_merge, on=qty_keys, how="left", validate="m:1")
    .merge(diag_merge, on=diag_keys, how="left", validate="m:1")
)
print(f"Before merge: {len(df):,} rows | After merge: {len(df_merged):,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Composite Anomaly Score

# COMMAND ----------

zscore_cols = [
    "proccodeproportionzscore",
    "qtyproportionzscore",
    "diagcodeproportionzscore",
    "modcodeproportionzscore",
    "procedure_volume_zscore",
    "global_procedure_zscore",
    "reservation_qty_zscore",
]

# ---- Count of dimensions exceeding threshold ----
# The three claim-line quantity scores measure the same thing (this line's units against the
# code's usual units) and fire together, so they count as one dimension: at most 5 in total.
line_qty_cols = ["procedure_volume_zscore", "global_procedure_zscore", "reservation_qty_zscore"]
dimensions = df_merged[zscore_cols[:4]].assign(line_quantity=df_merged[line_qty_cols].max(axis=1))
df_merged["n_anomaly_dimensions"] = dimensions.gt(outlier_threshold).sum(axis=1)

# ---- Max z-score across all dimensions ----
df_merged["max_zscore"] = df_merged[zscore_cols].max(axis=1, skipna=True)

# ---- Average z-score (kept for backward compatibility, but use with caution) ----
df_merged["average_procedure_zscore"] = df_merged[zscore_cols].mean(axis=1, skipna=True)
df_merged["average_procedure_zscore_class"] = classify_zscore(df_merged["average_procedure_zscore"])


# ---- Multi-dimension anomaly class ----
def classify_multi_dim(n):
    if n >= 4:
        return "multi_dimension_extreme"
    elif n == 3:
        return "multi_dimension_high"
    elif n == 2:
        return "multi_dimension_moderate"
    elif n == 1:
        return "single_dimension"
    else:
        return "normal"


df_merged["multi_dim_anomaly_class"] = df_merged["n_anomaly_dimensions"].apply(classify_multi_dim)

print("Multi-dimension anomaly distribution:")
print(df_merged["multi_dim_anomaly_class"].value_counts())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Provider-Level Anomaly Summary

# COMMAND ----------

provider_anomaly_summary = df_merged.groupby(provider_id).agg(
    # How many of their claims are anomalous in at least 1 dimension?
    pct_claims_any_anomaly=("n_anomaly_dimensions", lambda x: (x >= 1).mean()),
    # How many claims are flagged in 2+ dimensions?
    pct_claims_multi_anomaly=("n_anomaly_dimensions", lambda x: (x >= 2).mean()),
    # Max multi-dimension count across all their claims
    max_anomaly_dimensions=("n_anomaly_dimensions", "max"),
    # Average and max z-scores
    avg_max_zscore=("max_zscore", "mean"),
    peak_zscore=("max_zscore", "max"),
    # Per-dimension provider averages
    avg_proccode_z=("proccodeproportionzscore", "mean"),
    avg_qty_z=("qtyproportionzscore", "mean"),
    avg_diag_z=("diagcodeproportionzscore", "mean"),
    avg_mod_z=("modcodeproportionzscore", "mean"),
).reset_index()

# Size of the over-represented procedure codes: lines above the peer share, and paid on them
proccode_excess = (
    proccode_outliers.groupby(provider_id)[["ExcessLines", "ExcessPaid"]].sum()
    .rename(columns={"ExcessLines": "proccode_excess_lines", "ExcessPaid": "proccode_excess_paid"})
    .reset_index()
)
provider_anomaly_summary = provider_anomaly_summary.merge(proccode_excess, on=provider_id, how="left").fillna(
    {"proccode_excess_lines": 0, "proccode_excess_paid": 0}
)

provider_anomaly_summary.to_csv(f"{DATA_ROOT}/{prefix}_provider_anomaly_summary.csv", index=False)

print(f"Provider anomaly summary: {len(provider_anomaly_summary):,} providers")
print(provider_anomaly_summary.describe().T)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save Datasets

# COMMAND ----------

# i. Full dataset for model training (same columns as before; peer_group is a working column)
df_merged = df_merged.drop(columns="peer_group")
df_merged.to_csv(f"{DATA_ROOT}/{prefix}_data_including_analysis_results.csv.gz", index=False, compression="gzip")
print(f"Training data saved: {df_merged.shape}")

# COMMAND ----------

# ii. Risk score dataset
df_risk_score = (
    df_statistics.merge(proccode_merge, on=proccode_keys, how="left", validate="m:1")
    .merge(mod_merge, on=mod_keys, how="left", validate="m:1")
    .merge(qty_merge, on=qty_keys, how="left", validate="m:1")
    .merge(diag_merge, on=diag_keys, how="left", validate="m:1")
)
df_risk_score.to_csv(f"{DATA_ROOT}/{prefix}_overuse_statistics_for_risk_score.csv.gz", index=False, compression="gzip")
print(f"Risk score data saved: {df_risk_score.shape}")
