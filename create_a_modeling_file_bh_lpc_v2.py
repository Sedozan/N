# Databricks notebook source
# MAGIC %md
# MAGIC # Modeling File
# MAGIC
# MAGIC Prepares the claim lines for modeling: code combinations, patient and calendar features, visit frequency, and policy-limit features.
# MAGIC
# MAGIC One row per claim line, as before. Compared with the Jul 2026 version of the file:
# MAGIC - removed: `diag_1` to `diag_4` and `diag_proc_pair_1` to `diag_proc_pair_4` (the column a pair landed in depended on the line's other codes). Set `KEEP_POSITIONAL_PAIR_COLUMNS = True` to keep them until the model is retrained.
# MAGIC - added: 5 line-level and 4 provider-level diagnosis and procedure pair measures (see "Diagnosis and procedure pairs").
# MAGIC - new side files: `{prefix}_rare_diag_proc_pairs.csv` (the pairs behind the rare-pair measures, for the evidence card), `unique_proc_group_of_interest.csv`; `unique_diversity_ratio_df.csv` gains `effective_category_count`.

# COMMAND ----------

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning, module="threadpoolctl")

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.max_rows", 200)  # None would print every row of a large frame
pd.options.display.float_format = "{:.6f}".format

# COMMAND ----------

ROOT = "sedo.senou@azahcccs.gov"
workspace_path = dbutils.entry_point.getDbutils().notebook().getContext().notebookPath().get()
local_path = Path("/Workspace") / workspace_path.lstrip("/")
project = (local_path.parent.parent.parent / "data" / "project.txt").read_text().strip()
prefix = Path(f"/Workspace/Users/{ROOT}/Projects/{project}/data/prefix.txt").read_text().strip()

provider_id = "SProv_ID"
NEAR_LIMIT_THRESHOLD = 0.8  # "near the limit": at least 80% of the allowed count, without going over
N_OUTPUT_FILES = 5

# Diagnosis and procedure pairs: a pair is rare when all three hold (same rule as the expected-patterns rarity check)
PAIR_MIN_SUPPORT = 50          # other providers' lines of the procedure needed before a pair is judged
PAIR_RARE_SHARE = 0.01         # the pair is on under 1% of those lines
PAIR_MAX_OTHER_PROVIDERS = 1   # and at most one other provider uses it
PAIR_MIN_MEMBERS = 3           # and the provider bills it for at least this many patients (1 turns this off)
MIN_PROVIDER_LINES = 30        # lines a provider needs to count toward a peer median
KEEP_POSITIONAL_PAIR_COLUMNS = False  # True keeps diag_1..4 and diag_proc_pair_1..4 for an un-retrained model

DATA_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/data"
MODEL_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/models"
POLICY_PATH = f"/Workspace/Users/{ROOT}/data/external data/HCPCSCPTProcedureswithDailyLimits_cleaned.xlsx"

# Same peer groups as analyze_patterns_for_overuse_bh_lpc_v2; review with the SME
PEER_GROUPS = {
    "85": "therapist", "86": "therapist", "87": "therapist",
    "A4": "substance use counselor",
    "11": "psychologist",
    "08": "prescriber", "31": "prescriber", "19": "prescriber", "CN": "prescriber",
    "BC": "behavior analyst",
    "A6": "agency",
}

# Code columns stay text: inferring numbers drops leading zeros (SProv_ID 000078 -> 78)
TEXT_COLS = [
    "SProv_ID", "BProv_ID", "SProv_Type", "BProv_Type", "SProv_Loc_Cd", "BProv_Loc_Cd",
    "PROC_CD", "DIAG_CD_1", "DIAG_CD_2", "DIAG_CD_3", "DIAG_CD_4",
    "diag_root_1", "diag_root_2", "diag_root_3", "diag_root_4",
    "PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4", "proc_mod_grouped",
    "CLM_TYP", "FORM_TYP", "RESERVATION_IND", "MEMBER_GEO_COUNTY_CODE", "EVENT_PA_NO",
]

# Frequency code to days, for the policy windows
FREQ_CD_TO_DAYS = {"D": 1, "W": 7, "M": 30, "Y": 365, "L": 99999}
NO_LIMIT_VALUES = []  # limit values in the policy file that mean "no limit", e.g. [999]; check the file before setting
# What Limit 1 and Limit 2 count inside their window: "lines" (services, as before) or "units" (sum of QUANTITY_PAID).
# Limits such as 24 per day or 380 per year are almost certainly units; the table printed under "Policy Limits" shows which.
FREQ_LIMIT_BASIS = "lines"

AGE_GROUPS_MEDICAID = [
    (0, 3, "infants_and_toddlers"),
    (4, 20, "young_children"),
    (21, 64, "adults"),
    (65, 120, "seniors"),
]

# COMMAND ----------

# Functions

def get_season(dates):
    """Season from month and day; boundaries on the 21st of Mar, Jun, Sep and Dec."""
    md = dates.dt.month * 100 + dates.dt.day
    season = np.select([md >= 1221, md >= 921, md >= 621, md >= 321], ["Winter", "Fall", "Summer", "Spring"], "Winter")
    return pd.Series(season, index=dates.index).where(dates.notna())


def categorize_age_medicaid(age):
    conditions = [(age >= low) & (age <= high) for low, high, _ in AGE_GROUPS_MEDICAID]
    return pd.Series(np.select(conditions, [name for _, _, name in AGE_GROUPS_MEDICAID], "unknown"), index=age.index)


def age_at(date, birth):
    """Whole years between birth and date (birthday not yet reached that year counts one less)."""
    before_birthday = (date.dt.month < birth.dt.month) | ((date.dt.month == birth.dt.month) & (date.dt.day < birth.dt.day))
    return date.dt.year - birth.dt.year - before_birthday.astype(int)


def pair_reference(pairs, proc_lines, scope):
    """
    For each provider x pair (procedure, role, diagnosis family), looking only at OTHER providers
    within `scope` (a list of grouping columns, [] for everyone):
        support          their lines of the procedure
        share            the smoothed share of those lines that carry the pair
        other_providers  how many of them use the pair
    The provider's own lines are left out, so a heavy biller cannot make its own pairing look normal.
    """
    code = scope + ["PROC_CD"]
    pair = code + ["role", "dx3"]
    ref = pairs.groupby(pair + [provider_id]).size().rename("own_pair_lines").reset_index()
    ref["pair_lines"] = ref.groupby(pair)["own_pair_lines"].transform("sum")
    ref["pair_providers"] = ref.groupby(pair)[provider_id].transform("size")
    code_lines = proc_lines.groupby(code + [provider_id]).size().rename("own_code_lines").reset_index()
    code_lines["code_lines"] = code_lines.groupby(code)["own_code_lines"].transform("sum")
    ref = ref.merge(code_lines, on=code + [provider_id], validate="m:1")
    ref["support"] = ref["code_lines"] - ref["own_code_lines"]
    ref["share"] = (ref["pair_lines"] - ref["own_pair_lines"] + 0.5) / (ref["support"] + 1)
    ref["other_providers"] = ref["pair_providers"] - 1
    return ref[pair + [provider_id, "support", "share", "other_providers"]]


def trailing_window_counts(frame, limit_col, window_col, group_key):
    """
    For each line with a limit, over its provider-member-code group and the trailing window that ends on its
    service date (the service date is day 1 of the window):
        lines       how many lines fall in the window
        units       the QUANTITY_PAID summed over those lines
        first_date  the service date of the first of them
    Lines later in sort order on the same day are not counted, as before.
    """
    rows = frame[limit_col].notna() & frame[window_col].notna() & frame["SRV_BEG_CALENDAR_KEY"].notna()
    sub = frame.loc[rows, group_key + ["SRV_BEG_CALENDAR_KEY", window_col, "QUANTITY_PAID"]].sort_values(
        group_key + ["SRV_BEG_CALENDAR_KEY"], kind="stable"
    )
    idx, lines, units, firsts = [], [], [], []
    for _, g in sub.groupby(group_key, sort=False):
        dates = g["SRV_BEG_CALENDAR_KEY"].to_numpy(dtype="datetime64[D]")
        days = max(int(g[window_col].iloc[0]), 1)
        first = np.searchsorted(dates, dates - np.timedelta64(days - 1, "D"), side="left")
        running_units = np.concatenate([[0.0], np.cumsum(g["QUANTITY_PAID"].to_numpy(dtype=float))])
        idx.append(g.index.to_numpy())
        lines.append(np.arange(1, len(dates) + 1) - first)
        units.append(running_units[1:] - running_units[first])
        firsts.append(dates[first])
    if not idx:
        return pd.DataFrame({"lines": np.nan, "units": np.nan, "first_date": pd.NaT}, index=frame.index)
    return pd.DataFrame(
        {"lines": np.concatenate(lines), "units": np.concatenate(units), "first_date": pd.to_datetime(np.concatenate(firsts))},
        index=np.concatenate(idx),
    ).reindex(frame.index)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load Data

# COMMAND ----------

file_path = f"{DATA_ROOT}/{prefix}_data_including_analysis_results.csv.gz"
df = pd.read_csv(file_path, compression="gzip", low_memory=False, dtype={c: str for c in TEXT_COLS})

policy_df = pd.read_excel(POLICY_PATH, dtype={"PROC_CD": str})

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prepare the data

# COMMAND ----------

df[provider_id] = df[provider_id].astype(str)
fill_zero = ["PROC_CD", "PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4", "DIAG_CD_1", "DIAG_CD_2", "DIAG_CD_3", "DIAG_CD_4"]
df[fill_zero] = df[fill_zero].fillna("0").astype(str)
df[["POS_DESC", "SProv_Loc_Cd"]] = df[["POS_DESC", "SProv_Loc_Cd"]].fillna("Null")

quantity = df["QUANTITY_PAID"].astype(float)
if quantity.isna().any() or (quantity % 1 != 0).any():
    print(f"QUANTITY_PAID kept as decimal: {(quantity % 1 != 0).sum():,} fractional and {quantity.isna().sum():,} missing values")
    df["QUANTITY_PAID"] = quantity
else:
    df["QUANTITY_PAID"] = quantity.astype(int)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Features Engineering

# COMMAND ----------

# Diagnosis codes ordered descending and combined: the same set of codes always gives the same string
diag_sorted = np.sort(df[["DIAG_CD_1", "DIAG_CD_2", "DIAG_CD_3", "DIAG_CD_4"]].to_numpy(dtype=str), axis=1)[:, ::-1]
df["combined_diag_cd"] = [",".join(row) for row in diag_sorted]

if KEEP_POSITIONAL_PAIR_COLUMNS:
    # Old layout: the column a code lands in is its alphabetical rank among the line's codes, so the same
    # pair moves between columns. Superseded by the "Diagnosis and procedure pairs" section.
    df[["diag_1", "diag_2", "diag_3", "diag_4"]] = diag_sorted
    for i in range(1, 5):
        df[f"diag_proc_pair_{i}"] = df[f"diag_{i}"] + "__" + df["PROC_CD"]

# Procedure modifiers ordered descending
mods_sorted = np.sort(df[["PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4"]].to_numpy(dtype=str), axis=1)[:, ::-1]
df["proc_mod_grouped"] = [",".join(row) for row in mods_sorted]
df[["p_modif_1", "p_modif_2", "p_modif_3", "p_modif_4"]] = mods_sorted

df["procmodif_proc_pair"] = df["proc_mod_grouped"] + "__" + df["PROC_CD"]
df["diag_cd_1_proc_cd_pair"] = df["DIAG_CD_1"] + "__" + df["PROC_CD"]

# Prior authorization: a PA number of 0 means none
pa_number = df["EVENT_PA_NO"].where(~df["EVENT_PA_NO"].astype(str).str.strip().isin(["0", "0.0", ""]))
df["pa_available"] = pa_number.notna().astype(int)
providers_with_event_pa = df.loc[pa_number.notna(), provider_id].unique()
df["pa_flag"] = df[provider_id].isin(providers_with_event_pa).astype(int)

# Patient age at time of service (whole years)
df["SRV_BEG_CALENDAR_KEY"] = pd.to_datetime(df["SRV_BEG_CALENDAR_KEY"], errors="coerce")
df["DATE_OF_BIRTH"] = pd.to_datetime(df["DATE_OF_BIRTH"], errors="coerce")
df["patient_age"] = age_at(df["SRV_BEG_CALENDAR_KEY"], df["DATE_OF_BIRTH"])

# Features from service date
service_date = df["SRV_BEG_CALENDAR_KEY"]
df["service_day"] = service_date.dt.day
df["service_week"] = service_date.dt.strftime("%U")
df["service_month"] = service_date.dt.month
df["service_year"] = service_date.dt.year
df["service_season"] = get_season(service_date)
df["patient_age_group_medicaid"] = categorize_age_medicaid(df["patient_age"])

# ISO year and week for weekly counts: a %U week number restarts at 00 on Jan 1 and splits the week around New Year
iso = service_date.dt.isocalendar()
week_keys = pd.DataFrame({"iso_year": iso["year"], "iso_week": iso["week"]}, index=df.index)

# One peer group per provider, from the provider's most common type
provider_type = df.groupby(provider_id)["SProv_Type"].agg(lambda s: s.mode().iat[0])
peer_group = df[provider_id].map(provider_type.map(PEER_GROUPS).fillna(provider_type))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Diagnosis and procedure pairs
# MAGIC
# MAGIC Every diagnosis on a line (DIAG_CD_1 to 4) is paired with the line's procedure code. Each pair gets one number: of the lines OTHER providers bill for that procedure, the share that carry the same diagnosis family (first 3 characters) in the same role (primary = DIAG_CD_1, secondary = the rest).
# MAGIC
# MAGIC - Other providers are the provider's peer group when it has at least `PAIR_MIN_SUPPORT` lines of the procedure, otherwise all providers.
# MAGIC - A pair is rare when the support is there, the share is under `PAIR_RARE_SHARE`, at most `PAIR_MAX_OTHER_PROVIDERS` other provider uses it, and the provider bills it for at least `PAIR_MIN_MEMBERS` patients. A diagnosis belongs to the patient: one patient with an unusual diagnosis, seen many times, is not a billing pattern.
# MAGIC - The pairing runs in a working table (one row per line and diagnosis) that is never saved; the modeling file keeps one row per claim line.
# MAGIC
# MAGIC | Column | Level | Meaning |
# MAGIC |---|---|---|
# MAGIC | `primary_dx_share` | line | share for the primary diagnosis with this procedure (blank when not enough support or no primary diagnosis) |
# MAGIC | `primary_pair_rare` | line | 1 when the primary pair is rare |
# MAGIC | `n_secondary_dx` | line | secondary diagnosis families on the line |
# MAGIC | `min_secondary_pair_share` | line | share of the line's least common secondary pair (blank when none) |
# MAGIC | `any_rare_secondary` | line | 1 when any secondary pair is rare |
# MAGIC | `pct_lines_rare_primary_pair` | provider | share of the provider's lines with a rare primary pair |
# MAGIC | `paid_on_rare_primary_pairs` | provider | paid amount on those lines |
# MAGIC | `pct_lines_rare_secondary_pair` | provider | share of lines with a rare secondary pair |
# MAGIC | `dx_per_line_vs_peers` | provider | diagnosis families per line, divided by the peer group median |
# MAGIC
# MAGIC Which pairs are behind a provider's values is in `{prefix}_rare_diag_proc_pairs.csv`. These are code-mix measures: they raise a lead and never confirm a scheme without a quantity or payment measure.

# COMMAND ----------

dx_cols = ["DIAG_CD_1", "DIAG_CD_2", "DIAG_CD_3", "DIAG_CD_4"]
has_proc = df["PROC_CD"] != "0"
proc_lines = df.loc[has_proc, [provider_id, "PROC_CD"]].assign(peer_group=peer_group)

# Working table: one row per line x diagnosis. "line" is the row label of df.
pairs = (
    df.loc[has_proc, [provider_id, "MEMBER_KEY", "PROC_CD", "PMT_AMT", *dx_cols]].assign(peer_group=peer_group)
    .melt(id_vars=[provider_id, "MEMBER_KEY", "peer_group", "PROC_CD", "PMT_AMT"], value_vars=dx_cols,
          var_name="slot", value_name="dx", ignore_index=False)
    .rename_axis("line").reset_index()
)
pairs = pairs[~pairs["dx"].isin(["0", ""])].copy()
pairs["dx3"] = pairs["dx"].str[:3]
pairs["role"] = np.where(pairs["slot"] == "DIAG_CD_1", "primary", "secondary")
pairs = pairs.sort_values(["line", "slot"]).drop_duplicates(["line", "dx3"])  # a family repeated on a line counts once, as primary if it is the primary

# Reference among other providers: the peer group where it has enough lines of the procedure, else everyone
pair_key = ["PROC_CD", "role", "dx3", provider_id]
pairs = (
    pairs.merge(pair_reference(pairs, proc_lines, ["peer_group"]), on=["peer_group"] + pair_key, validate="m:1")
    .merge(pair_reference(pairs, proc_lines, []), on=pair_key, suffixes=("_peer", "_all"), validate="m:1")
)
use_peer = pairs["support_peer"] >= PAIR_MIN_SUPPORT
for col in ["support", "share", "other_providers"]:
    pairs[col] = pairs[f"{col}_peer"].where(use_peer, pairs[f"{col}_all"])
pairs["compared_with"] = np.where(use_peer, "peer group", "all providers")
enough_support = pairs["support"] >= PAIR_MIN_SUPPORT
pairs["share"] = pairs["share"].where(enough_support)  # no share without enough lines behind it
unusual = enough_support & (pairs["share"] < PAIR_RARE_SHARE) & (pairs["other_providers"] <= PAIR_MAX_OTHER_PROVIDERS)
pairs["patients"] = pairs.groupby(pair_key)["MEMBER_KEY"].transform("nunique")
pairs["rare"] = unusual & (pairs["patients"] >= PAIR_MIN_MEMBERS)
unusual_primary_lines = int((unusual & (pairs["role"] == "primary")).sum())

# Back to one row per claim line
primary = pairs[pairs["role"] == "primary"].set_index("line")
secondary = pairs[pairs["role"] == "secondary"].groupby("line")
df["primary_dx_share"] = primary["share"].reindex(df.index)
df["primary_pair_rare"] = primary["rare"].reindex(df.index, fill_value=False).astype(int)
df["n_secondary_dx"] = secondary.size().reindex(df.index, fill_value=0)
df["min_secondary_pair_share"] = secondary["share"].min().reindex(df.index)
df["any_rare_secondary"] = secondary["rare"].any().reindex(df.index, fill_value=False).astype(int)

# Provider level
provider_of_line = df[provider_id]
provider_peer = peer_group.groupby(provider_of_line).first()
provider_lines = provider_of_line.value_counts()
dx_per_line = ((df["DIAG_CD_1"] != "0").astype(int) + df["n_secondary_dx"]).groupby(provider_of_line).mean()
sized = provider_lines.reindex(dx_per_line.index) >= MIN_PROVIDER_LINES
peer_median_dx = dx_per_line[sized].groupby(provider_peer[sized]).median()

pair_provider = pd.DataFrame({
    "pct_lines_rare_primary_pair": df["primary_pair_rare"].groupby(provider_of_line).mean(),
    "paid_on_rare_primary_pairs": df["PMT_AMT"].where(df["primary_pair_rare"] == 1, 0).groupby(provider_of_line).sum(),
    "pct_lines_rare_secondary_pair": df["any_rare_secondary"].groupby(provider_of_line).mean(),
    "dx_per_line_vs_peers": (dx_per_line / provider_peer.map(peer_median_dx)).replace([np.inf, -np.inf], np.nan),
})
for col in pair_provider.columns:
    df[col] = provider_of_line.map(pair_provider[col])

# Evidence for the notes: which rare pairs, how many lines, how much paid, how unusual
rare_pair_evidence = (
    pairs[pairs["rare"]]
    .groupby([provider_id, "role", "dx3", "PROC_CD"])
    .agg(
        lines=("line", "size"),
        patients=("patients", "first"),
        paid=("PMT_AMT", "sum"),
        diag_codes=("dx", lambda s: ", ".join(sorted(s.unique()))),
        share_other_providers=("share", "first"),
        other_providers_using_pair=("other_providers", "first"),
        other_provider_lines_of_procedure=("support", "first"),
        compared_with=("compared_with", "first"),
    )
    .reset_index()
)
rare_pair_evidence["provider_lines"] = rare_pair_evidence[provider_id].map(provider_lines)
rare_pair_evidence.insert(1, "SProv_Name", rare_pair_evidence[provider_id].map(df.groupby(provider_id)["SProv_Name"].first()))
rare_pair_evidence = rare_pair_evidence.sort_values([provider_id, "paid"], ascending=[True, False])
rare_pair_evidence.to_csv(f"{DATA_ROOT}/{prefix}_rare_diag_proc_pairs.csv", index=False)

print(f"Pairs scored: {len(pairs):,} from {has_proc.sum():,} lines "
      f"({(pairs['compared_with'] == 'peer group').mean():.0%} against the peer group)")
# Calibration check: rare pairs should sit on a small share of lines and concentrate in few providers
rare_share = pair_provider["pct_lines_rare_primary_pair"]
print(f"Lines with a primary pair unusual among peers: {unusual_primary_lines:,}; "
      f"billed for {PAIR_MIN_MEMBERS}+ patients (rare): {df['primary_pair_rare'].sum():,} ({df['primary_pair_rare'].mean():.1%} of lines)")
print(f"Lines with a rare secondary pair: {df['any_rare_secondary'].sum():,} ({df['any_rare_secondary'].mean():.1%} of lines)")
print(f"Providers with any rare pair: {rare_pair_evidence[provider_id].nunique():,} of {len(pair_provider):,} | "
      f"with 10%+ of lines on rare primary pairs: {(rare_share >= 0.10).sum():,} | with 25%+: {(rare_share >= 0.25).sum():,}")
# Where the rare primary pairs sit. One peer group or a few diagnosis families carrying most of them points to a
# specialty inside the peer group (split PEER_GROUPS) more than to billing patterns.
share_by_group = pd.DataFrame({
    "providers": provider_peer.value_counts(),
    "with_10pct_rare_primary": (rare_share >= 0.10).groupby(provider_peer).sum(),
})
print("\nProviders with 10%+ of lines on rare primary pairs, by peer group:")
print(share_by_group.to_string())
top_families = (
    rare_pair_evidence[rare_pair_evidence["role"] == "primary"]
    .groupby("dx3").agg(providers=(provider_id, "nunique"), lines=("lines", "sum"), paid=("paid", "sum"))
    .sort_values("lines", ascending=False)
)
print(f"\nRare primary pairs by diagnosis family (top 10 of {len(top_families):,}):")
print(top_families.head(10).to_string())
del pairs, primary, secondary

# COMMAND ----------

# MAGIC %md
# MAGIC Days between visits of patients

# COMMAND ----------

df_visit = df[["MEMBER_KEY", "SRV_BEG_CALENDAR_KEY", provider_id]].drop_duplicates().sort_values(
    by=["MEMBER_KEY", provider_id, "SRV_BEG_CALENDAR_KEY"]
)
df_visit["days_since_last_visit"] = df_visit.groupby(["MEMBER_KEY", provider_id])["SRV_BEG_CALENDAR_KEY"].diff().dt.days

provider_gaps = df_visit.groupby(provider_id)["days_since_last_visit"].agg([
    ("prov_visit_gap_days_average", "mean"),
    ("prov_visit_gap_days_std", "std"),
    ("prov_visit_gap_days_min", "min"),
    ("prov_visit_gap_days_max", "max"),
    ("prov_visit_gap_days_median", "median"),
]).reset_index()

patient_gaps = df_visit.groupby("MEMBER_KEY")["days_since_last_visit"].agg([
    ("patient_visit_gap_days_average", "mean"),
    ("patient_visit_gap_days_std", "std"),
    ("patient_visit_gap_days_min", "min"),
    ("patient_visit_gap_days_max", "max"),
    ("patient_visit_gap_days_median", "median"),
]).reset_index()

provider_gaps.to_csv(f"{DATA_ROOT}/provider_gaps.csv", index=False)
patient_gaps.to_csv(f"{DATA_ROOT}/patient_gaps.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC Count of patients, procedure code groups and category mix per provider

# COMMAND ----------

unique_patient_df = df.groupby(provider_id)["MEMBER_KEY"].nunique().reset_index(name="unique_patients_count")
unique_patient_df.to_csv(f"{DATA_ROOT}/unique_patient_df.csv", index=False)

unique_group_counts = df.groupby(provider_id)["proc_cd_category"].nunique()
df["unique_proc_group_count"] = df[provider_id].map(unique_group_counts)
unique_proc_group_df = unique_group_counts.reset_index(name="unique_proc_group_count")
unique_proc_group_df.to_csv(f"{DATA_ROOT}/unique_proc_group_df.csv", index=False)

# For SME analyses: providers billing in more than one procedure category
by_provider = df.groupby(provider_id)
unique_proc_group_of_interest = pd.DataFrame({
    "unique_proc_group_count": unique_group_counts,
    "proc_cd_list": by_provider["PROC_CD"].agg(lambda x: str(sorted(x.unique(), reverse=True))),
    "proc_categorylist": by_provider["proc_cd_category"].agg(lambda x: str(sorted(map(str, x.unique()), reverse=True))),
    "provider_amt_paid_sum": by_provider["PMT_AMT"].sum(),
}).reset_index()
unique_proc_group_of_interest = unique_proc_group_of_interest[unique_proc_group_of_interest["unique_proc_group_count"] > 1]
unique_proc_group_of_interest.to_csv(f"{DATA_ROOT}/unique_proc_group_of_interest.csv", index=False)

# Category mix. category_diversity_ratio_average (categories per claim line) shrinks as volume grows, so it
# mostly measures size; kept for compatibility. effective_category_count is exp(Shannon entropy) of the
# provider's lines across categories: 1 = all in one category, 3 = spread evenly over three.
lines_per_provider = by_provider["UNIQUE_KEY"].nunique()
category_share = df.groupby([provider_id, "proc_cd_category"]).size().div(df.groupby(provider_id).size(), level=0)
unique_diversity_ratio_df = pd.DataFrame({
    "category_diversity_ratio_average": unique_group_counts / lines_per_provider,
    "effective_category_count": np.exp(-(category_share * np.log(category_share)).groupby(level=0).sum()),
}).reset_index()
unique_diversity_ratio_df.to_csv(f"{DATA_ROOT}/unique_diversity_ratio_df.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC Number of line items (lines for the same provider, patient and service date)

# COMMAND ----------

group_columns = [provider_id, "MEMBER_KEY", "SRV_BEG_CALENDAR_KEY"]
df["line_item_cnt"] = df.groupby(group_columns)["UNIQUE_KEY"].transform("count").astype(str)

# COMMAND ----------

# MAGIC %md
# MAGIC Member visit frequency (a visit is a distinct service date)

# COMMAND ----------

visits = pd.concat([df, week_keys], axis=1)

# Member level: visits per week and month across all providers
member_days = visits.drop_duplicates(subset=["MEMBER_KEY", "SRV_BEG_CALENDAR_KEY"])
weekly_visit_counts = member_days.groupby(["MEMBER_KEY", "iso_year", "iso_week"]).size().rename("patient_weekly_visit_count")
monthly_visit_counts = member_days.groupby(["MEMBER_KEY", "service_year", "service_month"]).size().rename("patient_monthly_visit_count")

df_merged = df.copy()
df_merged["patient_weekly_visit_count"] = (
    visits[["MEMBER_KEY", "iso_year", "iso_week"]]
    .merge(weekly_visit_counts.reset_index(), on=["MEMBER_KEY", "iso_year", "iso_week"], how="left", validate="m:1")
    ["patient_weekly_visit_count"].to_numpy()
)
df_merged = df_merged.merge(monthly_visit_counts.reset_index(), on=["MEMBER_KEY", "service_year", "service_month"], how="left")

# Provider level: visits per member with this provider over the whole period
provider_member_days = visits.drop_duplicates(subset=[provider_id, "MEMBER_KEY", "SRV_BEG_CALENDAR_KEY"])
provider_visit_counts = provider_member_days.groupby([provider_id, "MEMBER_KEY"]).size().reset_index(name="total_visit_frequency")

# Percentile classes within the provider's peer group: ABA and agency members are seen far more often than
# therapy members, so pooled percentiles would put almost every behavior analyst above the 99th
provider_visit_counts["peer_group"] = provider_visit_counts[provider_id].map(peer_group.groupby(df[provider_id]).first())
by_peer = provider_visit_counts.groupby("peer_group")["total_visit_frequency"]
visits_n = provider_visit_counts["total_visit_frequency"]
provider_visit_counts["visit_frequency_class"] = np.select(
    [visits_n > by_peer.transform("quantile", 0.99), visits_n > by_peer.transform("quantile", 0.98), visits_n > by_peer.transform("quantile", 0.95)],
    ["above 99th percentile", "above 98th percentile", "above 95th percentile"],
    "below 95th percentile",
)
df_merged = df_merged.merge(
    provider_visit_counts[[provider_id, "MEMBER_KEY", "visit_frequency_class", "total_visit_frequency"]],
    on=[provider_id, "MEMBER_KEY"], how="left", validate="m:1",
)

# COMMAND ----------

# MAGIC %md
# MAGIC Member visit frequency to a particular provider

# COMMAND ----------

provider_week_keys = provider_member_days.groupby([provider_id, "MEMBER_KEY", "iso_year", "iso_week"]).size().rename("weekly_provider_visit_count")
monthly_provider_patient_visits = (
    provider_member_days.groupby([provider_id, "MEMBER_KEY", "service_year", "service_month"]).size()
    .reset_index(name="monthly_provider_visit_count")
)
df_merged["weekly_provider_visit_count"] = (
    visits[[provider_id, "MEMBER_KEY", "iso_year", "iso_week"]]
    .merge(provider_week_keys.reset_index(), on=[provider_id, "MEMBER_KEY", "iso_year", "iso_week"], how="left", validate="m:1")
    ["weekly_provider_visit_count"].to_numpy()
)
df_merged = df_merged.merge(
    monthly_provider_patient_visits, on=[provider_id, "MEMBER_KEY", "service_year", "service_month"], how="left"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Policy Limits

# COMMAND ----------

df_merged["PROC_CD"] = df_merged["PROC_CD"].astype(str).str.strip()
policy_df["PROC_CD"] = policy_df["PROC_CD"].astype(str).str.strip()

for col in ["Procedure Maximum Occurrence", "Limit 1", "Frequency 1 Value", "Limit 2", "Frequency 2 Value"]:
    policy_df[col] = pd.to_numeric(policy_df[col], errors="coerce")

for col in ["Procedure Maximum Occurrence", "Limit 1", "Limit 2"]:
    policy_df[col] = policy_df[col].where(~policy_df[col].isin(NO_LIMIT_VALUES))

policy_df["window_1_days"] = policy_df["Frequency 1 Cd"].map(FREQ_CD_TO_DAYS) * policy_df["Frequency 1 Value"]
policy_df["window_2_days"] = policy_df["Frequency 2 Cd"].map(FREQ_CD_TO_DAYS) * policy_df["Frequency 2 Value"]

policy_cols = [
    "PROC_CD", "Procedure Maximum Occurrence",
    "Limit 1", "Frequency 1 Value", "Frequency 1 Cd", "window_1_days",
    "Limit 2", "Frequency 2 Value", "Frequency 2 Cd", "window_2_days",
]
duplicated = policy_df["PROC_CD"].duplicated(keep=False)
if duplicated.any():
    raise ValueError(f"Policy file has more than one row for {policy_df.loc[duplicated, 'PROC_CD'].nunique()} codes; the merge would duplicate claim lines")

df_pol = df_merged.merge(policy_df[policy_cols], on="PROC_CD", how="left", validate="m:1")

print(f"Rows: {len(df_pol):,}")
print(f"Rows with Limit 1: {df_pol['Limit 1'].notna().sum():,}")
print(f"Rows with Limit 2: {df_pol['Limit 2'].notna().sum():,}")

# What do the frequency limits count? If the units on one line are often near or above a limit that would allow
# only a handful of services, the limit is in units: set FREQ_LIMIT_BASIS = "units".
# A very large limit (999, 9999) is usually a placeholder for "no limit": add it to NO_LIMIT_VALUES.
limit_check = (
    df_pol[df_pol["Limit 1"].notna()]
    .groupby(["Limit 1", "Frequency 1 Value", "Frequency 1 Cd"], dropna=False)
    .agg(codes=("PROC_CD", "nunique"), lines=("PROC_CD", "size"), providers=(provider_id, "nunique"),
         median_units_per_line=("QUANTITY_PAID", "median"), max_units_per_line=("QUANTITY_PAID", "max"))
    .sort_values("lines", ascending=False)
    .reset_index()
)
print(f"\nFrequency limits on claim lines (counted in {FREQ_LIMIT_BASIS}):")
print(limit_check.head(12).to_string(index=False, float_format="{:g}".format))
print("Largest quantity limits (limit: lines):", df_pol["Procedure Maximum Occurrence"].value_counts().sort_index().tail(5).astype(int).to_dict())

# COMMAND ----------

# MAGIC %md
# MAGIC Rolling-window frequency count
# MAGIC
# MAGIC For each (provider, member, proc_cd) line with a limit, count the lines (or sum the units, per `FREQ_LIMIT_BASIS`) in the trailing window defined by the policy, ending on the service date. A window of N days covers N calendar days including the service date: a 1-per-day limit counts only that day. Both limits in the policy file are checked.

# COMMAND ----------

group_key = [provider_id, "MEMBER_KEY", "PROC_CD"]
window_1 = trailing_window_counts(df_pol, "Limit 1", "window_1_days", group_key)
window_2 = trailing_window_counts(df_pol, "Limit 2", "window_2_days", group_key)
df_pol["rolling_freq_count"] = window_1[FREQ_LIMIT_BASIS]  # lines or units in the window, per FREQ_LIMIT_BASIS
rolling_freq_count_2 = window_2[FREQ_LIMIT_BASIS]
first_in_window = window_1["first_date"]

print(f"Rolling freq stats ({FREQ_LIMIT_BASIS} in the window):\n{df_pol['rolling_freq_count'].describe()}")

# COMMAND ----------

# MAGIC %md
# MAGIC Quantity per occurrence

# COMMAND ----------

# Total quantity billed per (provider, member, proc, service_date)
qty_keys = [provider_id, "MEMBER_KEY", "PROC_CD", "SRV_BEG_CALENDAR_KEY"]
df_pol["total_quantity_billed"] = pd.to_numeric(df_pol.groupby(qty_keys)["QUANTITY_PAID"].transform("sum"), errors="coerce")

# COMMAND ----------

# MAGIC %md
# MAGIC Binary flags

# COMMAND ----------

# FREQUENCY: rolling count above Limit 1 or above Limit 2 in their windows
df_pol["frequency_exceeds_policy"] = (df_pol["rolling_freq_count"] > df_pol["Limit 1"]) | (rolling_freq_count_2 > df_pol["Limit 2"])

# QUANTITY: units billed that day vs Max Occurrence (max units per occurrence)
df_pol["quantity_exceeds_policy"] = df_pol["total_quantity_billed"] > df_pol["Procedure Maximum Occurrence"]

print("Frequency violations (Limit 1 or 2):", df_pol["frequency_exceeds_policy"].sum())
print("Quantity violations:              ", df_pol["quantity_exceeds_policy"].sum())

# COMMAND ----------

# MAGIC %md
# MAGIC Continuous utilization ratios

# COMMAND ----------

# How close to the frequency ceiling? 1.0 = at the limit, > 1.0 = exceeded; the higher of the two limits
ratio_1 = df_pol["rolling_freq_count"] / df_pol["Limit 1"]
ratio_2 = rolling_freq_count_2 / df_pol["Limit 2"]
df_pol["freq_utilization_ratio"] = np.fmax(ratio_1, ratio_2).clip(upper=5.0)  # cap at 5x to avoid inf distortion

# How close to the quantity ceiling?
df_pol["qty_utilization_ratio"] = (df_pol["total_quantity_billed"] / df_pol["Procedure Maximum Occurrence"]).clip(upper=5.0)

# Fill NaN (codes with no policy limit) with 0; has_freq_limit and has_qty_limit tell the two apart
for col in ["freq_utilization_ratio", "qty_utilization_ratio"]:
    df_pol[col] = df_pol[col].fillna(0)

print("Frequency utilization ratio:")
print(df_pol.loc[df_pol["freq_utilization_ratio"] > 0, "freq_utilization_ratio"].describe())
print("\nQuantity utilization ratio:")
print(df_pol.loc[df_pol["qty_utilization_ratio"] > 0, "qty_utilization_ratio"].describe())

# COMMAND ----------

# MAGIC %md
# MAGIC Velocity features
# MAGIC
# MAGIC Pace of use inside the current window: Limit 1 utilization divided by the share of the window used so far, counted from the first service in the trailing window. It needs at least two services; one service has no pace and scores 0.
# MAGIC
# MAGIC Two of 4 allowed services on consecutive days score far above 1.0 (front-loading); two services six months apart in a 12-month window score about 1.0.

# COMMAND ----------

# Days elapsed since the first service for this combo (kept as before)
first_svc = df_pol.groupby(group_key)["SRV_BEG_CALENDAR_KEY"].transform("min")
df_pol["days_into_window"] = (df_pol["SRV_BEG_CALENDAR_KEY"] - first_svc).dt.days.clip(lower=1)

# Share of the policy window used so far, from the first service inside the trailing window
days_used = (df_pol["SRV_BEG_CALENDAR_KEY"] - first_in_window).dt.days + 1
df_pol["pct_window_elapsed"] = (days_used / df_pol["window_1_days"]).clip(lower=0.01, upper=1.0)

velocity = ratio_1 / df_pol["pct_window_elapsed"]
df_pol["freq_velocity"] = velocity.where(window_1["lines"] >= 2).replace([np.inf, -np.inf], np.nan).fillna(0).clip(upper=20.0)

print("Velocity stats (where at least two services in the window):")
print(df_pol.loc[df_pol["freq_velocity"] > 0, "freq_velocity"].describe())

# COMMAND ----------

# MAGIC %md
# MAGIC Provider-level policy aggregates
# MAGIC
# MAGIC Frequency measures over lines with a frequency limit; quantity measures over service days with a quantity limit (before, the quantity measures only looked at lines that also had a frequency limit).

# COMMAND ----------

df_with_limit = df_pol[df_pol["freq_utilization_ratio"] > 0]
freq_agg = df_with_limit.groupby(provider_id).agg(
    prov_mean_freq_ratio=("freq_utilization_ratio", "mean"),
    prov_max_freq_ratio=("freq_utilization_ratio", "max"),
    prov_std_freq_ratio=("freq_utilization_ratio", "std"),
    prov_mean_velocity=("freq_velocity", "mean"),
    prov_max_velocity=("freq_velocity", "max"),
    prov_freq_violations=("frequency_exceeds_policy", "sum"),
    prov_total_limited_claims=("freq_utilization_ratio", "count"),
)

# One row per (provider, member, code, service date) with a quantity limit
qty_days = df_pol[df_pol["Procedure Maximum Occurrence"].notna()].drop_duplicates(subset=qty_keys)
qty_agg = qty_days.groupby(provider_id).agg(
    prov_mean_qty_ratio=("qty_utilization_ratio", "mean"),
    prov_max_qty_ratio=("qty_utilization_ratio", "max"),
    prov_qty_violations=("quantity_exceeds_policy", "sum"),
    qty_limited_days=("quantity_exceeds_policy", "size"),
)

prov_policy_agg = freq_agg.join(qty_agg, how="outer")
prov_policy_agg["prov_freq_violation_rate"] = (prov_policy_agg["prov_freq_violations"] / prov_policy_agg["prov_total_limited_claims"]).fillna(0)
prov_policy_agg["prov_qty_violation_rate"] = (prov_policy_agg["prov_qty_violations"] / prov_policy_agg["qty_limited_days"]).fillna(0)
prov_policy_agg = prov_policy_agg[[
    "prov_mean_freq_ratio", "prov_max_freq_ratio", "prov_std_freq_ratio",
    "prov_mean_qty_ratio", "prov_max_qty_ratio",
    "prov_mean_velocity", "prov_max_velocity",
    "prov_freq_violations", "prov_qty_violations", "prov_total_limited_claims",
    "prov_freq_violation_rate", "prov_qty_violation_rate",
]].reset_index()

df_pol = df_pol.merge(prov_policy_agg, on=provider_id, how="left", validate="m:1")

# Fill for providers with no limited codes
for col in prov_policy_agg.columns:
    if col != provider_id:
        df_pol[col] = df_pol[col].fillna(0)

print("Provider-level policy aggregates:")
print(prov_policy_agg.describe().T)

# COMMAND ----------

# MAGIC %md
# MAGIC Cross-code "near limit" pattern
# MAGIC
# MAGIC A code counts as near its limit when the provider's highest count for a member in a window reaches 80% of the limit without going over. Codes limited to 1 are left out: one use is simply the limit, so they cannot be "near" it.

# COMMAND ----------

def near_ratio(count, limit):
    """count / limit when the limit is at least 2 and the count is within [ceil(80% of limit), limit]."""
    near = (limit >= 2) & (count >= np.ceil(NEAR_LIMIT_THRESHOLD * limit)) & (count <= limit)
    return (count / limit).where(near)


line_near_ratio = np.fmax(
    near_ratio(df_pol["rolling_freq_count"], df_pol["Limit 1"]),
    near_ratio(rolling_freq_count_2, df_pol["Limit 2"]),
)
prov_proc_near = line_near_ratio.groupby([df_pol[provider_id], df_pol["PROC_CD"]]).max().dropna()

cross_code_pattern = prov_proc_near.groupby(level=0).agg(
    n_codes_near_limit="size",
    avg_ratio_near_limit="mean",
).rename_axis(provider_id).reset_index()

df_pol = df_pol.merge(cross_code_pattern, on=provider_id, how="left", validate="m:1")
df_pol["n_codes_near_limit"] = df_pol["n_codes_near_limit"].fillna(0).astype(int)
df_pol["avg_ratio_near_limit"] = df_pol["avg_ratio_near_limit"].fillna(0)

print("Cross-code near-limit pattern:")
print(cross_code_pattern.describe())

# COMMAND ----------

# MAGIC %md
# MAGIC Has-limit indicator & PA count

# COMMAND ----------

df_pol["has_freq_limit"] = df_pol["Limit 1"].notna().astype(int)
df_pol["has_qty_limit"] = df_pol["Procedure Maximum Occurrence"].notna().astype(int)

# Distinct prior authorizations per (provider, member, proc); a PA number of 0 is not a PA
pa_by_line = df_pol["EVENT_PA_NO"].where(df_pol["pa_available"] == 1)
df_pol["total_pa_available"] = pa_by_line.groupby([df_pol[k] for k in group_key]).transform("nunique").fillna(0).astype(int)

# COMMAND ----------

# MAGIC %md
# MAGIC Export violations

# COMMAND ----------

freq_viol_cols = [
    "BProv_ID", provider_id, "SProv_Name", "MEMBER_KEY", "PROC_CD", "proc_mod_grouped",
    "SRV_BEG_CALENDAR_KEY", "rolling_freq_count", "Limit 1", "Frequency 1 Value", "Frequency 1 Cd",
    "Limit 2", "Frequency 2 Value", "Frequency 2 Cd", "freq_utilization_ratio", "freq_velocity",
    "frequency_exceeds_policy", "total_pa_available", "patient_age",
]
freq_viol_cols = [c for c in freq_viol_cols if c in df_pol.columns]
df_pol.loc[df_pol["frequency_exceeds_policy"], freq_viol_cols].to_csv(f"{DATA_ROOT}/frequency_limit_output.csv", index=False)

qty_viol_cols = [
    "BProv_ID", provider_id, "SProv_Name", "MEMBER_KEY", "PROC_CD", "proc_mod_grouped",
    "SRV_BEG_CALENDAR_KEY", "total_quantity_billed", "Procedure Maximum Occurrence",
    "qty_utilization_ratio", "quantity_exceeds_policy", "total_pa_available", "patient_age",
]
qty_viol_cols = [c for c in qty_viol_cols if c in df_pol.columns]
df_pol.loc[df_pol["quantity_exceeds_policy"], qty_viol_cols].to_csv(f"{DATA_ROOT}/quantity_limit_output.csv", index=False)

print(f"Frequency violations exported: {df_pol['frequency_exceeds_policy'].sum():,}")
print(f"Quantity violation lines exported: {df_pol['quantity_exceeds_policy'].sum():,} "
      f"({qty_days['quantity_exceeds_policy'].sum():,} service days)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save Dataset

# COMMAND ----------

# Claim (visit) ID from provider, member and service date: the same visit keeps the same ID across runs
df_pol["claim_id"] = (
    df_pol[provider_id].astype(str) + "_" + df_pol["MEMBER_KEY"].astype(str)
    + "_" + df_pol["SRV_BEG_CALENDAR_KEY"].dt.strftime("%Y%m%d").fillna("nodate")
)

provider_features = df_pol

print(f"Shape: {provider_features.shape}")
print("\n")
print("Number of unique procedure modifier and procedure pairs: ", provider_features["procmodif_proc_pair"].nunique())
print("Number of unique diagnosis code and procedure pairs: ", provider_features["diag_cd_1_proc_cd_pair"].nunique())

# COMMAND ----------

# Split into files of about equal size, each provider's lines in one file
# (np.array_split on a DataFrame breaks on pandas 3)
lines_per_provider = provider_features[provider_id].value_counts().sort_index()
lines_before = lines_per_provider.cumsum() - lines_per_provider
file_of_provider = (lines_before * N_OUTPUT_FILES // len(provider_features)).clip(upper=N_OUTPUT_FILES - 1)
file_number = provider_features[provider_id].map(file_of_provider).astype(int)

for i in range(N_OUTPUT_FILES):
    provider_features[file_number == i].to_csv(
        f"{DATA_ROOT}/{prefix}_train_and_test_data_overuse_encounter_{i}.csv.gz", index=False, compression="gzip"
    )
print(file_number.value_counts().sort_index().rename("lines per file").to_string())
