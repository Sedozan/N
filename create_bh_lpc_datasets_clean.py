# Databricks notebook source
# MAGIC %md
# MAGIC **Objective:** build the BH claims dataset (in-scope provider types, specialty filter, member info, derived features) in one pass and save `{prefix}_data.csv.gz`.
# MAGIC
# MAGIC Flow: filter and join in Spark, cast Decimal columns, one `toPandas()`, add the pandas features, save. No intermediate CSVs.

# COMMAND ----------

from functools import reduce
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    USLaborDay,
    USMemorialDay,
    USThanksgivingDay,
)
from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType

pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.max_rows", 200)  # None would print every row of a large frame
pd.options.display.float_format = "{:.6f}".format

# COMMAND ----------

# MAGIC %md
# MAGIC ## Config

# COMMAND ----------

ROOT = "sedo.senou@azahcccs.gov"
provider_id = "SProv_ID"

notebook_path = dbutils.entry_point.getDbutils().notebook().getContext().notebookPath().get()
config_dir = (Path("/Workspace") / notebook_path.lstrip("/")).parent.parent / "data"
project = (config_dir / "project.txt").read_text().strip()
prefix = (config_dir / "prefix.txt").read_text().strip()

DATA_ROOT = f"/Workspace/Users/{ROOT}/Projects/{project}/data"
EXTERNAL_DIR = f"/Workspace/Users/{ROOT}/data/external data"

# COMMAND ----------

# MAGIC %md
# MAGIC ## Scope and columns

# COMMAND ----------

COS_01_47 = ("01", "47")

# SProv_Type: (allowed COS_CODE values, required specialty codes or None)
INCLUSION_RULES = {
    "A4": (("47",), None),     # LISAC
    "A6": (("47",), None),     # rural substance abuse transitional agency
    "11": (COS_01_47, None),   # psychologist
    "85": (COS_01_47, None),   # LCSW
    "86": (COS_01_47, None),   # LMFT
    "87": (COS_01_47, None),   # LPC
    "BC": (COS_01_47, None),   # BCBA
    "CN": (COS_01_47, None),   # clinical nurse specialist
    "08": (COS_01_47, ("191", "192", "195", "951", "954")),  # MD, psychiatry specialties
    "31": (COS_01_47, ("191", "192", "195", "965")),         # DO, psychiatry specialties
    "19": (COS_01_47, ("098",)),                             # nurse practitioner, psychiatric
}

# Office and home E/M visits
CODES_TO_EXCLUDE = [
    "99203", "99204", "99205", "99213", "99214", "99215",
    "99342", "99344", "99345", "99348", "99349", "99350",
]

AMOUNT_COLS = ["QUANTITY_PAID", "ALLOW_AMT", "BILL_AMT", "PMT_AMT"]
MEMBER_COLS = ["GENDER", "MEMBER_GEO_COUNTY_CODE", "METRO_RURAL", "RESERVATION_IND"]

SELECTED_COLS = [
    "UNIQUE_KEY", "MEMBER_KEY", "DATE_OF_BIRTH", "ELIGIBILITY_KEY",
    "SRV_BEG_CALENDAR_KEY", "SRV_END_CALENDAR_KEY", "SERVICE_WEEK", "NPI_KEY",
    "BProv_ID", "SProv_ID", "BProv_Loc_Cd", "SProv_Loc_Cd", "BProv_Name", "SProv_Name",
    "BProv_Type", "SProv_Type", "BProv_Type_Desc", "SProv_Type_Desc",
    "PROC_CD", "PROC_CD_DESC",
    "DIAG_CD_1", "DIAG_CD_1_DESC", "DIAG_CD_2", "DIAG_CD_2_DESC",
    "DIAG_CD_3", "DIAG_CD_3_DESC", "DIAG_CD_4", "DIAG_CD_4_DESC",
    "PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4",
    *AMOUNT_COLS,
    "FORM_TYP", "FORM_TYP_DESC", "COS_DESC", "POS_DESC", "CLM_TYP", "CLM_TYP_DESC",
    "EVENT_PA_NO", "PHARMACY_KEY", "PRESCRIBING_PROVIDER_KEY", "REFERRING_PROVIDER_KEY", "UB_KEY",
    "CLAIM_ON_CASE_DETAILS", "specialty_codes",
]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load and filter (Spark)

# COMMAND ----------

def rule_condition(prov_type, cos_codes, specialty_codes):
    cond = (F.col("SProv_Type") == prov_type) & F.col("COS_CODE").isin(*cos_codes)
    if specialty_codes:
        # A provider with no specialty row has null specialty_codes, so the condition is false
        cond = cond & F.arrays_overlap("specialty_codes", F.array(*[F.lit(c) for c in specialty_codes]))
    return cond


def decimals_to_primitive(sdf):
    """toPandas turns Decimal columns into Python Decimal objects: slow and memory heavy."""
    return sdf.select([
        F.col(f.name).cast("long" if f.dataType.scale == 0 else "double").alias(f.name)
        if isinstance(f.dataType, DecimalType) else F.col(f.name)
        for f in sdf.schema.fields
    ])


in_scope = reduce(lambda a, b: a | b, (rule_condition(t, *rule) for t, rule in INCLUSION_RULES.items()))

spec_by_prov = (
    spark.table("main.prod_input.provider_specialties")
    .withColumn("specialty_code", F.split(F.col("Specialty").cast("string"), "-").getItem(0))
    .groupBy("Prov_id")
    .agg(F.collect_set("specialty_code").alias("specialty_codes"))
)

members = spark.table("main.prod_input.mbr_member_info").select("MEMBER_KEY", *MEMBER_COLS)
if members.groupBy("MEMBER_KEY").count().filter("count > 1").limit(1).count():
    raise ValueError("mbr_member_info has more than one row per MEMBER_KEY; the join would duplicate claim lines")

base = (
    spark.table("main.prod_input.all_data_c_a")
    .withColumn(provider_id, F.trim(F.col(provider_id)))
    .filter(F.col(provider_id).isNotNull() & ~F.col(provider_id).isin("", "NA"))
    .withColumn(
        "SProv_ID_pad",
        F.when(F.length(provider_id) < 6, F.lpad(provider_id, 6, "0")).otherwise(F.col(provider_id)),
    )
)

spark_ds = (
    base.join(spec_by_prov, base.SProv_ID_pad == spec_by_prov.Prov_id, "left")
    .filter(in_scope)
    .filter(~F.col("PROC_CD").isin(CODES_TO_EXCLUDE))  # note: also drops lines with a null PROC_CD
    .join(members, "MEMBER_KEY", "left")
    .select(*SELECTED_COLS, *MEMBER_COLS)
    .withColumns({c: F.col(c).cast("double") for c in AMOUNT_COLS})
)
spark_ds = decimals_to_primitive(spark_ds)

# COMMAND ----------

df_bh = spark_ds.toPandas()

# Fallback if the driver still cannot take the collect: one typed Spark write, one pandas read.
# STAGE = f"/Volumes/<catalog>/<schema>/<volume>/{prefix}_claims_stage"
# spark_ds.write.mode("overwrite").parquet(STAGE)
# df_bh = pd.read_parquet(STAGE)

print(f"{len(df_bh):,} rows")
print(df_bh["SProv_Type"].value_counts().to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Diagnosis category

# COMMAND ----------

diag_hierarchy = (
    pd.read_csv(f"{EXTERNAL_DIR}/icd_10_diagnosis_code_root_and_category.csv", dtype=str)
    .rename(columns={"diag_cd_root": "diag_root"})
    .set_index("diag_root")
)
assert diag_hierarchy.index.is_unique, "duplicate diag roots in the ICD-10 hierarchy file"

for i in range(1, 5):
    df_bh[f"diag_root_{i}"] = df_bh[f"DIAG_CD_{i}"].str[:3]

for i in range(1, 5):
    for level in ("I", "II", "III"):
        df_bh[f"diag_{i}_level_{level}"] = df_bh[f"diag_root_{i}"].map(diag_hierarchy[f"category_level_{level}"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Procedure category
# MAGIC
# MAGIC CPT ranges live in `external data/cpt_categories.csv` (columns `start, end, category`). One-time export from the old notebook, run where `cpt_categories` is defined:
# MAGIC ```python
# MAGIC fixed = dict(cpt_categories)
# MAGIC fixed.pop(("0640", "0860T"), None)  # typo row that swallowed 0640T to 0860T
# MAGIC fixed[("4000F", "4563F")] = "Therapeutic, Preventive or Other Interventions"  # label had smart quotes
# MAGIC pd.DataFrame([(s, e, c) for (s, e), c in fixed.items()], columns=["start", "end", "category"]) \
# MAGIC     .to_csv(f"/Workspace/Users/{ROOT}/data/external data/cpt_categories.csv", index=False)
# MAGIC ```

# COMMAND ----------

def code_key(code):
    """'0362T' -> ('T', 362), '90837' -> ('', 90837). A range only matches codes with its own suffix."""
    suffix = code[-1] if code[-1].isalpha() else ""
    return suffix, int(code[:-1] if suffix else code)


cpt_ranges = []
for start, end, category in pd.read_csv(f"{EXTERNAL_DIR}/cpt_categories.csv", dtype=str).itertuples(index=False):
    (start_sfx, lo), (end_sfx, hi) = code_key(start), code_key(end)
    assert start_sfx == end_sfx, f"CPT range {start} to {end} mixes code types"
    cpt_ranges.append((start_sfx, lo, hi, category))
cpt_ranges.sort(key=lambda r: r[2] - r[1])  # narrowest range wins: E/M (98000-99499) beats Medicine (90281-99607)

hcpcs_mapping = (
    pd.read_csv(f"{EXTERNAL_DIR}/hcpcs_major_categories_description.csv", dtype=str)
    .rename(columns={"HCPCS Codes": "hcpcs_root", "Description": "proc_category"})
    .drop_duplicates("hcpcs_root")
)
hcpcs_category = dict(zip(hcpcs_mapping["hcpcs_root"], hcpcs_mapping["proc_category"]))


def classify_proc_cd(proc_cd):
    if not isinstance(proc_cd, str) or not proc_cd.strip():
        return "Unknown"
    code = proc_cd.strip()
    if code[0].isalpha():  # HCPCS Level II
        return hcpcs_category.get(code[0], "Unknown HCPCS Category")
    try:
        suffix, number = code_key(code)
    except ValueError:
        return "Unknown"
    return next((cat for sfx, lo, hi, cat in cpt_ranges if sfx == suffix and lo <= number <= hi), "Unknown")


# Classify each distinct code once, then map
proc_lookup = {c: classify_proc_cd(c) for c in df_bh["PROC_CD"].dropna().unique()}
df_bh["proc_cd_category"] = df_bh["PROC_CD"].map(proc_lookup).fillna("Unknown")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Holiday service flag

# COMMAND ----------

class MajorHolidays(AbstractHolidayCalendar):
    # Actual dates, not observed days
    rules = [
        Holiday("New Year's Day", month=1, day=1),
        USMemorialDay,
        Holiday("Independence Day", month=7, day=4),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25),
    ]


# Calendar keys arrive as int64 (float64 if any are null); Int64 handles both
df_bh["SRV_BEG_CALENDAR_KEY"] = pd.to_datetime(
    df_bh["SRV_BEG_CALENDAR_KEY"].astype("Int64").astype("string"), format="%Y%m%d"
)
service_date = df_bh["SRV_BEG_CALENDAR_KEY"]
holidays = MajorHolidays().holidays(service_date.min(), service_date.max())
df_bh["is_major_holiday_service"] = service_date.dt.normalize().isin(holidays).astype(int)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Quantity class
# MAGIC
# MAGIC Mid-rank percentile of `QUANTITY_PAID` within each group, so tied values share one percentile: a group where almost every line is 1 unit puts the 1s at "medium" and the rare large quantities at the top.

# COMMAND ----------

QTY_GROUP = "proc_cd_category"
QTY_LABELS = ["low", "medium", "high", "very high", "extreme"]

qty = df_bh.groupby(QTY_GROUP)["QUANTITY_PAID"]
qty_pct = (qty.rank() - 0.5) / qty.transform("count")
df_bh["quantity_percentile"] = pd.cut(qty_pct, bins=[0, 0.25, 0.5, 0.75, 0.99, 1], labels=QTY_LABELS).astype("object")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Save final data

# COMMAND ----------

# Same column order as before: member info last
data_merged_patient = df_bh[[c for c in df_bh.columns if c not in MEMBER_COLS] + MEMBER_COLS]

out_path = f"{DATA_ROOT}/{prefix}_data.csv.gz"
data_merged_patient.to_csv(out_path, index=False, compression="gzip")

size_mb = Path(out_path).stat().st_size / 1e6
print(f"{len(data_merged_patient):,} rows, {size_mb:.0f} MB -> {out_path}")
if size_mb > 200:
    print("Warning: workspace files written from a cluster are capped at 256 MB; move this output to a UC volume.")
