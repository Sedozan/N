# Databricks notebook source
# MAGIC %md
# MAGIC # Expected patterns v2: BH outpatient
# MAGIC
# MAGIC BH outpatient copy of the DME notebook: same engine, only section 1 differs. Selection matches create_bh_oc_datasets_using_prod_input: COS_DESC = MENTAL HEALTH SERVICES and the five servicing provider types in BH_OC_PROV_TYPES. No BH rule pack yet: the outputs are rarity leads (provider_summary, rarity_lines).
# MAGIC
# MAGIC Three detectors on paid claim lines:
# MAGIC 1. **Rule registry.** Coding and policy rules written against code classes (not hand-picked pairs). Every rule carries its source and a confidence tier.
# MAGIC 2. **Conditional rarity.** How unusual a modifier set, diagnosis or age band is *for that procedure code*, computed without the provider's own lines (leave-one-provider-out) and smoothed for low volume. This is the part aimed at unknown schemes.
# MAGIC 3. **Member histories.** Rentals past the purchase price, rentals after a purchase, duplicate rental months, repeat purchases, supplies with no base equipment on file, DME billed on nursing facility per diem days.
# MAGIC
# MAGIC A **data guard** tests every rule against how the whole provider population bills. A rule that most compliant suppliers would break (the 2025 L1902 RT/LT case) is marked SUSPECT and kept out of referrals until someone confirms it.
# MAGIC
# MAGIC Confidence tiers:
# MAGIC | Tier | Meaning | Can create a referral |
# MAGIC |---|---|---|
# MAGIC | policy_direct | The rule is stated in an AHCCCS or CMS Medicaid NCCI source | Yes, if ACTIVE |
# MAGIC | policy_mapped | AHCCCS names the items; the HCPCS mapping is ours and unverified | Yes, if ACTIVE |
# MAGIC | logic | Impossible by definition (two 24-hour stays on one interior day) | Yes, if ACTIVE |
# MAGIC | coding_convention | National HCPCS or DME MAC convention; AHCCCS adoption unconfirmed | Coding pattern tier only |
# MAGIC | analytic | Data-derived threshold or history check; a lead | Lead tier only |
# MAGIC
# MAGIC Outputs (one set per category): line hits, rule guard, provider findings (long), provider summary, edit-gap summary, rarity lines.

# COMMAND ----------

from functools import reduce
from datetime import datetime

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

try:
    spark  # noqa: F821  (provided by Databricks)
except NameError:  # local runs
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.getOrCreate()

try:
    display  # noqa: F821
except NameError:
    def display(df, n=20):
        df.show(n, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Run configuration

# COMMAND ----------

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# Where to write results. None: keep the DataFrames in memory and display summaries only.
OUTPUT_SCHEMA = None            # set to a schema you can create tables in, e.g. "main.fwa_sandbox"; None keeps results in memory only
WRITE_MODE = "overwrite"        # "append" keeps every run (each row carries run_id); "overwrite" keeps only the latest

# CSV export (section 9). Runs after the pipeline from the in-memory results, so it works with or without OUTPUT_SCHEMA.
try:
    ROOT = spark.sql("SELECT current_user()").first()[0]
except Exception:
    ROOT = "sedo.senou@azahcccs.gov"
EXPORT_CSV = True
EXPORT_DIR = f"/Workspace/Users/{ROOT}/Projects/expected_transaction_patterns/Bh_Outpatient_Analysis/results"
# Which outputs to export per category; a category without rules has no line_hits, rule_guard or edit_gaps (skipped).
EXPORT_KEYS = ["rule_guard", "line_hits", "edit_gaps", "provider_findings", "provider_summary", "rarity_lines"]
OUTPUT_PREFIX = "expected_patterns_"

# Peer rule used across the project (v10.4): providers with at least 20 paid lines form the peer group.
PEER_MIN_LINES = 20

# Data guard. A rule is SUSPECT (looks like how the population bills, not a violation) when either:
#  - more than GUARD_PROVIDER_SHARE of providers with GUARD_MIN_SCOPE_LINES+ in-scope lines break it on at least
#    GUARD_CONVENTION_RATE of their own in-scope lines (a habit, not an accident), or
#  - it hits more than GUARD_LINE_SHARE of all in-scope lines and the hits come from 2+ providers
#    (two large suppliers can set a convention: the 2025 BREG and DJO L1902 case).
# With fewer than GUARD_MIN_PROVIDERS billing in scope the guard cannot tell a habit from a violation: UNTESTED.
GUARD_LINE_SHARE = 0.25
GUARD_PROVIDER_SHARE = 0.30
GUARD_CONVENTION_RATE = 0.50
GUARD_MIN_SCOPE_LINES = 5
GUARD_MIN_PROVIDERS = 5

# Referral tiers
TIER1_MIN_DOLLARS = 1000.0      # dollars at issue on ACTIVE policy/logic rules
TIER1_MIN_HITS = 3
TIER2_MIN_HITS = 5
PEER_HIGH_PCTL = 0.95
LEAD_MIN_LIFT = 2.0             # the provider's hit rate must be at least this multiple of the rule's population rate...
LEAD_Z = 3.0                    # ...measured on the lower confidence bound of the provider's rate (Wilson, one-sided z=3),
                                # so a supplier with 8 hits in 15 lines does not clear the bar by chance
NOC_MIN_PAID_SHARE = 0.10      # NOC lead also needs at least this share of the provider's paid dollars
NOC_NEAR_PA_MIN_SHARE = 0.60   # NOC lead: of the provider's NOC lines priced within 15% of a PA threshold or above it
                               # (5 or more), this share sits just under the threshold with no PA

# Conditional rarity
RARITY_MIN_SUPPORT = 50         # lines of the code, excluding the provider's own
RARITY_MAX_P = 0.01             # smoothed share of the code's lines below this
RARITY_MAX_OTHER_PROVIDERS = 1  # used by at most this many other providers
RARITY_ALPHA = 1.0              # smoothing weight

# Placeholder spellings for "no modifier" seen in the project data (0 and -1) plus common blanks.
MOD_PLACEHOLDERS = ["", "0", "00", "-1", "NAN", "NONE", "NULL", "NA"]

# Canonical columns. Map each to the source column; None when the source lacks it.
# Defaults match the 2025 DME extract (dme_train_and_test_data_overuse_encounter.csv.gz).
# The scoring files use PROC_MOD_1..4 and DIAG_CD_1: override per category below.
DEFAULT_COLUMN_MAP = {
    "line_id": "UNIQUE_KEY",
    "claim_id": None,
    "member_id": "MEMBER_KEY",
    "dob": "DATE_OF_BIRTH",
    "dos": "SRV_BEG_CALENDAR_KEY",
    "proc": "PROC_CD",
    "proc_desc": "PROC_CD_DESC",
    "mods": ["p_modif_1", "p_modif_2", "p_modif_3", "p_modif_4"],
    "prov_id": "SProv_ID",
    "prov_name": "SProv_Name",
    "units": "QUANTITY_PAID",
    "paid": "PMT_AMT",
    "dx": ["diag_1", "diag_2", "diag_3", "diag_4"],
    "enc_ind": "ENC_CLM_IND",
    "pa_no": "EVENT_PA_NO",     # prior authorization number on the claim (same column the NEMT notebook detects)
    "billed": "BILL_AMT",       # kept for reference only; no rule or measure uses it unless PA_CONFIG["price_basis"] says so
    "altcs": None,              # optional: column that is true/Y for ALTCS members (changes the equipment PA threshold)
    "ihs_638": "ihs_provider",  # 'Y' when the provider is IHS (FFS PA exempt). If 638 tribal facilities are not flagged
                                # here too, they can still appear in PA findings
}

# Prior authorization (AHCCCS FFS Ch. 13 p.7; FFS PA requirements page).
PA_CONFIG = {
    # PA rules test FFS claims only. Managed care contractors set their own PA rules (AMPM 310-P: "The Contractor
    # may require PA"). Confirm that 'C' is the FFS claim value of ENC_CLM_IND before relying on this.
    "apply_to_enc": ["C"],
    "supply_threshold": 100.0,              # consumable supplies billed in excess of $100
    "equipment_threshold_acute": 300.0,     # equipment and prosthetics: price over $300 for acute members
    "equipment_threshold_altcs": 500.0,     # ... and over $500 for ALTCS members
    "equipment_threshold_unknown": 500.0,   # ALTCS status unknown: use the higher threshold (never over-flags)
    "orthotic_threshold_21plus": 300.0,     # orthotics over $300 for members 21 and older
    # Price basis for the PA thresholds. "paid" (default): the supplier cannot inflate it, and since paid never exceeds
    # billed, a paid amount over the threshold is over it under any reading of "price" or "billed". The cost is a miss
    # on lines where the billed amount crossed the threshold and the fee schedule paid less. "billed" is there only to
    # study pricing choices on manually priced codes (for example E1399), never for dollar exposure.
    "price_basis": "paid",
    "split_window_days": 7,                 # lines of one item for one member, same provider, this close together
    "near_threshold_band": 0.85,            # NOC pricing band just under a threshold: 85% to 100% of it
    "placeholders": ["", "0", "NA", "N/A", "NONE", "NULL", "NAN", "UNKNOWN"],
}

BH_OC_PROV_TYPES = [
    "BH OUTPATIENT CLINIC",
    "INTEGRATED CLINICS",
    "COUNSELING ONLY FACILTY",
    "RURAL SUBSTANCE ABUSE TRANSITIONAL AGCY",
    "FEDERALLY QUALIFIED HEALTH CENTER (FQHC)",
]

# One entry per claim category. "source" is a table name, a file path (csv/csv.gz/parquet/delta), or a DataFrame.
# The 2025 extract lives under /Workspace, which executors may not read: load it with pandas and pass
# spark.createDataFrame(pd.read_csv(path, compression="gzip", dtype=str)) as the source, or copy it to a Volume.
# "filter_sql" narrows a shared table to the category (for example COS 15 DME and COS 40 supplies per FFS Chapter 13).
# "history_categories": categories whose lines count as member history (base equipment, purchases).
CATEGORIES = {
    "DME": {
        "source": "main.prod_input.all_paid_services",
        "filter_sql": None,
        "column_map": {},
        "rules": "DME",
        "rarity_contexts": [("proc", "mod_key"), ("proc", "dx3"), ("proc", "age_band")],
        "noc_class": "NOC_DME",
        "history_categories": ["DME"],
        "enabled": False,
    },
    # Scaling: these run the rarity engine and the cross-category rules now; their rule packs are the next build.
    "BH_RESIDENTIAL": {
        "source": None, "filter_sql": None,
        "column_map": {"mods": ["PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4"], "dx": ["DIAG_CD_1"], "claim_id": "claim_id"},
        "rules": "BH_RESIDENTIAL",
        "rarity_contexts": [("proc", "mod_key"), ("proc", "dx3"), ("proc", "age_band")],
        "noc_class": None, "history_categories": [], "enabled": False,
    },
    # NEMT runs as two populations: IHS and non-IHS transport follow different rules, so they are not peers.
    "NEMT_NOT_IHS": {
        "source": "main.prod_input.all_paid_services",
        "filter_sql": "upper(trim(COS_DESC)) = 'NON-EMERGENCY TRANSPORTATION' "
                      "AND coalesce(upper(trim(ihs_provider)), '') <> 'Y'",
        "column_map": {"mods": ["PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4"], "dx": ["DIAG_CD_1"], "claim_id": "CLAIM_ID"},
        "rules": None,
        "rarity_contexts": [("proc", "mod_key"), ("proc", "age_band")],
        "noc_class": None, "history_categories": [], "enabled": False,
    },
    "NEMT_IHS": {
        "source": "main.prod_input.all_paid_services",
        "filter_sql": "upper(trim(COS_DESC)) = 'NON-EMERGENCY TRANSPORTATION' AND upper(trim(ihs_provider)) = 'Y'",
        "column_map": {"mods": ["PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4"], "dx": ["DIAG_CD_1"], "claim_id": "CLAIM_ID"},
        "rules": None,
        "rarity_contexts": [("proc", "mod_key"), ("proc", "age_band")],
        "noc_class": None, "history_categories": [], "enabled": False,
    },
    # Same selection as create_bh_oc_datasets_using_prod_input: COS_DESC plus these servicing provider types.
    # The spellings must match the data exactly ("FACILTY" included); the pre-flight check lists any that match no line.
    "BH_OUTPATIENT": {
        "source": "main.prod_input.all_paid_services",
        "filter_sql": "upper(trim(COS_DESC)) = 'MENTAL HEALTH SERVICES' AND upper(trim(SProv_Type_Desc)) IN ("
                      + ", ".join(f"'{t}'" for t in BH_OC_PROV_TYPES) + ")",
        "expected_values": {"SProv_Type_Desc": BH_OC_PROV_TYPES},
        "column_map": {"mods": ["PROC_MOD_1", "PROC_MOD_2", "PROC_MOD_3", "PROC_MOD_4"],
                       "dx": ["DIAG_CD_1", "DIAG_CD_2", "DIAG_CD_3", "DIAG_CD_4"], "claim_id": "CLAIM_ID"},
        "rules": None,
        "rarity_contexts": [("proc", "mod_key"), ("proc", "dx3"), ("proc", "age_band")],
        "noc_class": None, "history_categories": [], "enabled": True,
    },
}

# Stay sources: per diem days used by overlap rules. Lines are exploded to days; an "interior" day is one
# where the day before and the day after are also covered, so admission, discharge and transfer days never hit.
STAYS = {
    "NF": {
        "source": None,                 # nursing facility paid lines (institutional)
        "filter_sql": None,
        "member_id": "MEMBER_KEY",
        "start": "SRV_BEG_CALENDAR_KEY",
        "end": "SRV_END_CALENDAR_KEY",
        "rev_cd": "REV_CD",             # None if the source has no revenue code
        "include_rev_prefixes": ["019"],  # AHCCCS NF day codes 0191 to 0193 (feature dictionary v2.4)
        "exclude_rev_prefixes": ["018"],  # leave of absence and bed hold: member not in the facility
        "max_days_per_line": 62,
    },
    "BH_RES": {
        "source": None, "filter_sql": None,
        "member_id": "MEMBER_KEY", "start": "SRV_BEG_CALENDAR_KEY", "end": "SRV_END_CALENDAR_KEY",
        "rev_cd": None, "proc": "PROC_CD", "include_procs": ["H0017", "H0018", "H0019"],
        "include_rev_prefixes": None, "exclude_rev_prefixes": None, "max_days_per_line": 62,
    },
}

# Optional reference files (download from CMS/AHCCCS; the workspace cannot fetch them itself).
REFERENCES = {
    # Medicaid NCCI DME MUE file (quarterly, CMS). Medicaid MUEs are applied per claim line.
    "mue": {"source": None, "proc_col": "HCPCS/CPT Code", "value_col": "DME Supplier Services MUE Values"},
    # Medicaid NCCI DME PTP file (quarterly, CMS). Unique to Medicaid; Medicare has no DME PTP edits.
    "ptp": {"source": None, "col1": "Column 1", "col2": "Column 2", "mod_ind": "Modifier 0=not allowed 1=allowed 9=not applicable",
            "eff": "Effective Date", "del": "Deletion Date *=no data"},
    # AHCCCS DME fee schedule purchase price per code (NU). When absent, the purchase benchmark is the
    # median paid NU line for the code (at least 10 lines from at least 3 providers).
    "purchase_price": {"source": None, "proc_col": "PROC_CD", "price_col": "PURCHASE_PRICE"},
    # Member date of death.
    "dod": {"source": None, "member_col": "MEMBER_KEY", "dod_col": "DATE_OF_DEATH"},
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Code classes
# MAGIC
# MAGIC Selectors: exact codes, ranges (`E0250-E0310`, same letter and length), prefixes (`A4*`), and other classes (`@SUPPLY`).
# MAGIC `source` says where the membership comes from. Classes marked *mapping* are AHCCCS item lists that we translated to HCPCS; check them before relying on edge codes.

# COMMAND ----------

CODE_CLASSES = {
    # Broad families
    "SUPPLY": {"codes": "A4206-A8004, B4034-B4162, T4521-T4544",
               "desc": "Disposable medical, surgical, respiratory, enteral and incontinence supplies",
               "source": "HCPCS Level II structure"},
    "ORTHOTIC": {"codes": "L0112-L4631", "desc": "Orthotic procedures and devices", "source": "HCPCS Level II structure"},
    "PROSTHETIC": {"codes": "L5000-L9900", "desc": "Prosthetic procedures and devices", "source": "HCPCS Level II structure"},
    "NON_RENTABLE": {"codes": "@SUPPLY, @ORTHOTIC, @PROSTHETIC",
                     "desc": "Items purchased outright: supplies, orthotics, prosthetics", "source": "HCPCS Level II structure"},
    "EQUIPMENT": {"codes": "E0100-E8002, K0001-K0014, K0455, K0738, K0800-K0899",
                  "desc": "Durable equipment that is purchased or rented (excludes K-code supplies and accessories)",
                  "source": "HCPCS Level II structure"},

    # Bases that count one per member per date (Medicaid NCCI Ch. XII M.17)
    "WC_BASE": {"codes": "K0001-K0009, K0010-K0014, K0800-K0899, E1031, E1035-E1039, E1050, E1060, E1070, E1083-E1093, "
                         "E1100, E1110, E1130, E1140, E1150, E1160, E1161, E1170-E1172, E1180, E1190, E1195, E1200, "
                         "E1220-E1224, E1229-E1240, E1250-E1295",
                "desc": "Wheelchair, transport chair and power mobility bases", "source": "HCPCS descriptors"},
    "WALKER": {"codes": "E0130-E0149", "desc": "Walkers", "source": "HCPCS descriptors"},
    "HOSP_BED": {"codes": "E0250, E0251, E0255, E0256, E0260, E0261, E0265, E0266, E0270, E0290-E0297, E0300-E0304",
                 "desc": "Hospital beds", "source": "HCPCS descriptors"},
    "PAP": {"codes": "E0470-E0472, E0601", "desc": "CPAP and bi-level devices", "source": "HCPCS descriptors"},
    "O2_EQUIP": {"codes": "E0424-E0444, E1390-E1392, K0738", "desc": "Oxygen equipment and contents", "source": "HCPCS descriptors"},
    "NEBULIZER": {"codes": "E0565-E0585", "desc": "Nebulizers and compressors", "source": "HCPCS descriptors"},
    "VENT": {"codes": "E0465-E0467", "desc": "Home ventilators", "source": "HCPCS descriptors"},
    "APNEA": {"codes": "E0618, E0619", "desc": "Apnea monitors", "source": "AHCCCS FFS Ch. 13 p.6"},
    "INSULIN_PUMP": {"codes": "E0784, E0787", "desc": "External insulin pumps", "source": "HCPCS descriptors"},
    "NON_SIDED_BASE": {"codes": "@WC_BASE, @WALKER, @HOSP_BED, @PAP, @NEBULIZER, @VENT, @APNEA, @INSULIN_PUMP, "
                                "E0163-E0171, E0600, E0607, E0630-E0640, E0720-E0730, E0779-E0783, E0482, E0483, "
                                "E0277, E0184-E0187, E0196, E0371-E0373, E1390-E1392, K0455, B9002",
                       "desc": "Equipment bases with no body side: one unit per member per date",
                       "source": "Medicaid NCCI Ch. XII M.17; HCPCS descriptors"},

    # Sided items (RT/LT expected)
    "SIDED_OP": {"codes": "L1810-L2999, L3000-L3649, L5000-L5999, A5500-A5514, L8020-L8035",
                 "desc": "Lower limb orthoses and prostheses, orthopedic and diabetic footwear, breast prostheses",
                 "source": "DME MAC policy articles A52457, A52465, A52496, A52481, A52478; Medicaid NCCI Ch. XII M.15"},
    "AFO_BASE": {"codes": "L1900-L1990", "desc": "Ankle-foot orthosis bases", "source": "HCPCS descriptors"},
    "KO_BASE": {"codes": "L1810-L1860", "desc": "Knee orthosis bases", "source": "HCPCS descriptors"},

    # Age and AHCCCS-specific
    "INCONTINENCE": {"codes": "T4521-T4544", "desc": "Incontinence briefs, pull-ons, liners", "source": "HCPCS descriptors"},

    # Accessories and their bases (history checks)
    "PAP_SUPPLY": {"codes": "A7027-A7039, A7044-A7046", "desc": "PAP interfaces, tubing, filters, headgear",
                   "source": "HCPCS descriptors"},
    "NEB_SUPPLY": {"codes": "A7003-A7017", "desc": "Nebulizer administration sets and accessories", "source": "HCPCS descriptors"},
    "PUMP_SUPPLY": {"codes": "A4224-A4232", "desc": "External insulin pump supplies", "source": "HCPCS descriptors"},

    # Rental classes excluded from the purchase-price cap (rent-only or continuous rental)
    "RENT_ONLY": {"codes": "@VENT, @APNEA, @O2_EQUIP",
                  "desc": "Rented continuously: ventilators (AHCCCS does not buy them), apnea monitors, oxygen",
                  "source": "AHCCCS FFS Ch. 13 pp.6-7"},

    # Customized items: never part of the NF per diem (Exh. 22-1)
    "CUSTOMIZED": {"codes": "K0005, K0008, K0009, E1220, K0813-K0899, E1399, E2609, E2617",
                   "desc": "Customized or configurable items", "source": "AHCCCS Exh. 22-1 (customized DME excluded); mapping"},

    # Nursing facility per diem contents (AHCCCS FFS Exh. 22-1 equipment, 22-2 supplies). Mapping: item names to HCPCS.
    "NF_PERDIEM_DME": {"codes": "E0100-E0105, E0110-E0117, E0130-E0149, E0154-E0159, E0163-E0171, "
                                "E0250, E0251, E0255, E0256, E0260, E0261, E0265, E0266, E0270, E0290-E0297, E0300-E0304, "
                                "E0271-E0273, E0280, E0305, E0310, E0181-E0199, E0277, E0371-E0373, "
                                "E0210, E0215, E0217, E0238, E0249, E0607, E0570-E0585, E0600, E0621-E0640, E0776, B9002, "
                                "K0001-K0004, K0006, K0007, E1037-E1039, E2601, E2602, E0550-E0560",
                       "desc": "Canes, crutches, walkers, commodes, hospital beds, pressure surfaces, heating pads, glucose monitors, "
                               "nebulizers, suction, lifts, IV poles, feeding pumps, non-customized manual chairs, general cushions, humidifiers",
                       "source": "AHCCCS FFS Exh. 22-1 (rev. 05/04/2026); mapping"},
    "NF_PERDIEM_SUPPLY": {"codes": "A6448-A6455, A4244-A4247, A4310-A4358, A4250, A4253, A4554, A6010-A6447, A4927, A4930, "
                                   "E0191, T4521-T4544, A4520, A4553, B4081-B4083, A4206-A4215, A4361-A4437, A5051-A5093, "
                                   "A5120-A5131, A6250, A4565, A4450, A4452, A4490-A4510, A4931, A4932, A4623-A4629, A7520-A7527",
                          "desc": "Bandages, wipes, urological supplies, test strips, underpads, dressings, gloves, heel protectors, "
                                  "incontinence, NG tubing, needles and syringes, ostomy, skin sealants, slings, tape, TED hose, "
                                  "thermometers, tracheostomy supplies",
                          "source": "AHCCCS FFS Exh. 22-2 (rev. 05/04/2026); mapping"},

    # Not otherwise classified codes
    "NOC_DME": {"codes": "E1399, A9999, A4649, K0108, K0898, K0899, E1229, K0009, L0999, L1499, L2999, L3649, L3999, "
                         "L5999, L7499, L8039, L8499, L8699, B9998, B9999, A6261, A6262, T5999, A4335, A4421, A4913, E1699",
                "desc": "Miscellaneous, unlisted and not-otherwise-specified codes", "source": "HCPCS descriptors"},

    "REPAIR_LABOR": {"codes": "K0739, L4205, L7520", "desc": "Repair labor for DME, orthotics, prosthetics (per 15 minutes)",
                     "source": "HCPCS descriptors"},

    # Scaling: behavioral health residential per diem
    "BH_RES_PERDIEM": {"codes": "H0017, H0018, H0019", "desc": "Behavioral health residential per diem",
                       "source": "HCPCS descriptors"},
}

# Modifier sets
RENTAL_MODS = ["RR", "LL", "KR", "KI", "KJ"]          # LL is AHCCCS lease/rental (FFS Ch. 13 p.6)
PURCHASE_MODS = ["NU", "UE", "NR"]                      # NR: new when rented, later purchased
REPLACE_REPAIR_MODS = ["RA", "RB"]
ACQUISITION_MODS = RENTAL_MODS + PURCHASE_MODS + REPLACE_REPAIR_MODS + ["KH", "MS"]
PROCEDURE_ONLY_MODS = ["76", "77", "25", "26", "TC", "22", "51", "59", "XE", "XS", "XP", "XU"]
NCCI_BYPASS_MODS = ["59", "XE", "XS", "XP", "XU", "E1", "E2", "E3", "E4", "FA", "F1", "F2", "F3", "F4", "F5", "F6", "F7",
                    "F8", "F9", "TA", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "LT", "RT", "LC", "LD", "RC",
                    "LM", "RI", "24", "25", "57", "58", "78", "79", "27", "91"]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Rule registry
# MAGIC
# MAGIC `disposition`: **edit_gap** (a prepayment edit should have denied the line; goes to the policy team), **provider_pattern** (a supplier's rate is the finding), **member_episode** (dollars computed across a member's history), **lead** (needs review before anything else).

# COMMAND ----------

RULES = {
    "DME": [
        {"rule_id": "DME-001", "name": "Deleted modifier RP", "type": "mod_present",
         "scope": None, "params": {"any_of": ["RP"]},
         "confidence": "coding_convention", "severity": "low", "disposition": "edit_gap",
         "source": "CMS transmittal R582OTN: RP deleted from HCPCS effective 12/31/2008; replaced by RA and RB",
         "rationale": "A modifier that has not existed since 2008 should not pass a front-end edit."},
        {"rule_id": "DME-002", "name": "Purchase and rental modifiers on one line", "type": "mod_conflict",
         "scope": None, "params": {"set_a": PURCHASE_MODS, "set_b": RENTAL_MODS},
         "confidence": "coding_convention", "severity": "medium", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.6 (modifier designates new, rental or replacement); HCPCS modifier definitions",
         "rationale": "A line cannot be both a purchase and a rental; payment depends on which."},
        {"rule_id": "DME-003", "name": "Rental modifier on a supply, orthotic or prosthetic", "type": "mod_present",
         "scope": "NON_RENTABLE", "params": {"any_of": RENTAL_MODS},
         "confidence": "coding_convention", "severity": "high", "disposition": "edit_gap",
         "source": "HCPCS structure: supplies are consumed, O&P devices are fitted to one member; replaces 2025 manual pairs (A4253 RR, A7003 RR, L5xxx RR)",
         "rationale": "These items are bought, not rented. A paid rental line means a pricing or edit failure."},
        {"rule_id": "DME-004", "name": "Used-equipment modifier on a supply, orthotic or prosthetic", "type": "mod_present",
         "scope": "NON_RENTABLE", "params": {"any_of": ["UE"]},
         "confidence": "coding_convention", "severity": "medium", "disposition": "edit_gap",
         "source": "HCPCS UE definition (purchase of used equipment)",
         "rationale": "Disposables and fitted devices are not resold as used equipment."},
        {"rule_id": "DME-005", "name": "Ventilator purchase", "type": "mod_present",
         "scope": "VENT", "params": {"any_of": PURCHASE_MODS},
         "confidence": "policy_direct", "severity": "high", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.7: AHCCCS does not cover the purchase of ventilators; rented month to month",
         "rationale": "A paid purchase line contradicts the coverage rule."},
        {"rule_id": "DME-006", "name": "Apnea monitor billed without RR", "type": "mod_absent",
         "scope": "APNEA", "params": {"none_of": ["RR", "LL"]},
         "confidence": "policy_direct", "severity": "medium", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.6: bill E0618 or E0619 with the RR modifier",
         "rationale": "Apnea monitors are rented under AHCCCS billing rules."},
        {"rule_id": "DME-007", "name": "Equipment line with no purchase, rental or repair modifier", "type": "mod_absent",
         "scope": "EQUIPMENT", "params": {"none_of": ACQUISITION_MODS},
         "confidence": "policy_mapped", "severity": "medium", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.6: without an appropriate modifier the claim will be denied",
         "rationale": "Paid equipment lines with no acquisition modifier mean the price basis is unknown."},
        {"rule_id": "DME-008", "name": "Bilateral surgical modifier 50 on DME, O&P or supplies", "type": "mod_present",
         "scope": "@EQUIPMENT, @NON_RENTABLE", "params": {"any_of": ["50"]},
         "confidence": "policy_direct", "severity": "low", "disposition": "edit_gap",
         "source": "Medicaid NCCI Ch. XII M.12: modifier 50 is for bilateral surgical procedures, not non-surgical items; items use RT/LT (M.15)",
         "rationale": "Coding error; can double units on one line."},
        {"rule_id": "DME-009", "name": "RT and LT on the same line", "type": "mod_conflict",
         "scope": None, "params": {"set_a": ["RT"], "set_b": ["LT"]},
         "confidence": "coding_convention", "severity": "low", "disposition": "edit_gap",
         "source": "DME MAC joint publication (CGS, Nov 2023): bill each side on its own line; RTLT on one line is rejected",
         "rationale": "Two sides on one line hide whether two items were delivered."},
        {"rule_id": "DME-010", "name": "Sided orthosis, prosthesis or footwear without RT or LT", "type": "mod_absent",
         "scope": "SIDED_OP", "params": {"none_of": ["RT", "LT"]},
         "confidence": "coding_convention", "severity": "low", "disposition": "provider_pattern",
         "source": "DME MAC policy articles A52457, A52465, A52496, A52481; Medicaid NCCI Ch. XII M.15",
         "rationale": "Without a side, duplicate items for one limb cannot be told apart from a bilateral pair. AHCCCS may not require it: the guard decides."},
        {"rule_id": "DME-011", "name": "Same base equipment more than once per member per date", "type": "units_per_day",
         "scope": "NON_SIDED_BASE", "params": {"max_units": 1, "by_side": False},
         "confidence": "policy_direct", "severity": "high", "disposition": "provider_pattern",
         "source": "Medicaid NCCI Ch. XII M.17: one unit per DME item per date; backup or duplicate DME is not generally paid",
         "rationale": "Covers the RT/LT disguise on items with no body side (2025 list: E0601 RT/LT, K0001 RT/LT, E1390 RT/LT)."},
        {"rule_id": "DME-012", "name": "Two different wheelchair bases same member same date", "type": "distinct_codes_per_day",
         "scope": "WC_BASE", "params": {"by_side": False},
         "confidence": "policy_direct", "severity": "high", "disposition": "provider_pattern",
         "source": "Medicaid NCCI Ch. XII D.1: two different wheelchair bases shall not be reported separately",
         "rationale": "One member uses one base on a date."},
        {"rule_id": "DME-013", "name": "Two different walkers same member same date", "type": "distinct_codes_per_day",
         "scope": "WALKER", "params": {"by_side": False},
         "confidence": "policy_direct", "severity": "medium", "disposition": "provider_pattern",
         "source": "Medicaid NCCI Ch. XII E.1: different types of similar equipment shall not be reported separately",
         "rationale": "Similar equipment on one date."},
        {"rule_id": "DME-014", "name": "Two different hospital beds same member same date", "type": "distinct_codes_per_day",
         "scope": "HOSP_BED", "params": {"by_side": False},
         "confidence": "policy_direct", "severity": "high", "disposition": "provider_pattern",
         "source": "Medicaid NCCI Ch. XII E.1",
         "rationale": "Similar equipment on one date."},
        {"rule_id": "DME-015", "name": "Two orthosis bases for the same region and side same date", "type": "distinct_codes_per_day",
         "scope": "AFO_BASE", "params": {"by_side": True, "also_units": True},
         "confidence": "policy_direct", "severity": "high", "disposition": "provider_pattern",
         "source": "Medicaid NCCI Ch. XII F.1: one orthosis base code per anatomical region per limb",
         "rationale": "Only flags lines with the same explicit side, so bilateral pairs never hit."},
        {"rule_id": "DME-016", "name": "Two knee orthosis bases for the same side same date", "type": "distinct_codes_per_day",
         "scope": "KO_BASE", "params": {"by_side": True, "also_units": True},
         "confidence": "policy_direct", "severity": "high", "disposition": "provider_pattern",
         "source": "Medicaid NCCI Ch. XII F.1",
         "rationale": "Same as DME-015 for the knee."},
        {"rule_id": "DME-017", "name": "Incontinence briefs for a member under age 3", "type": "age_range",
         "scope": "INCONTINENCE", "params": {"min_age": 3, "max_age": None},
         "confidence": "policy_direct", "severity": "medium", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.3: briefs covered for members over age 3 and under 21 (EPSDT, AMPM 430); adults under 310-P conditions",
         "rationale": "Diapers for infants are not a covered benefit."},
        {"rule_id": "DME-018", "name": "DME or supplies on a nursing facility per diem day", "type": "overlap_stay",
         "scope": "@NF_PERDIEM_DME, @NF_PERDIEM_SUPPLY", "params": {"stay": "NF", "exclude_scope": "CUSTOMIZED"},
         "confidence": "policy_mapped", "severity": "high", "disposition": "provider_pattern",
         "source": "AHCCCS FFS Exh. 22-1 and 22-2 (rev. 05/04/2026); AMPM 310-R: non-customized DME and all supplies are in the NF per diem and may not be billed separately",
         "rationale": "Double payment: the facility is already paid for the item. Interior stay days only. The exhibits are the FFS lists; "
                      "for ALTCS contractor encounters AMPM 1210 lets the facility contract set the contents, so read encounter (E) hits with that caveat."},
        {"rule_id": "DME-019", "name": "Rental payments past the purchase price", "type": "rental_cap",
         "scope": "EQUIPMENT", "params": {"exclude_scope": "RENT_ONLY", "episode_gap_days": 62, "min_benchmark_lines": 10,
                                          "min_benchmark_providers": 3},
         "confidence": "policy_direct", "severity": "high", "disposition": "member_episode",
         "source": "A.A.C. R9-22-212: total rental expense may not exceed the purchase cost; AMPM 310-P",
         "rationale": "Estimated excess = cumulative rental paid in the episode minus the purchase benchmark."},
        {"rule_id": "DME-020", "name": "Rental after the member bought the same item", "type": "rental_after_purchase",
         "scope": "EQUIPMENT", "params": {"min_gap_days": 30, "window_days": 1825},
         "confidence": "policy_mapped", "severity": "high", "disposition": "member_episode",
         "source": "A.A.C. R9-22-212 (rent or purchase, whichever is less); Medicaid NCCI Ch. XII M.17 (duplicate DME)",
         "rationale": "A member who owns the item should not also be renting it."},
        {"rule_id": "DME-021", "name": "More than one rental month per member per item per calendar month", "type": "rental_month_dup",
         "scope": "EQUIPMENT", "params": {},
         "confidence": "policy_direct", "severity": "high", "disposition": "member_episode",
         "source": "Medicaid NCCI Ch. XII M.17; HCPCS RR unit is one month",
         "rationale": "Two suppliers (or one supplier twice) renting the same item to one member in one month."},
        {"rule_id": "DME-022", "name": "Same base equipment bought again within 12 months", "type": "repeat_purchase",
         "scope": "NON_SIDED_BASE", "params": {"window_days": 365, "exclude_mods": ["RA", "RB"]},
         "confidence": "analytic", "severity": "medium", "disposition": "lead",
         "source": "Threshold is ours. AHCCCS Ch. 13 sets no useful-life rule; Medicare uses 5 years. RA (replacement) lines excluded.",
         "rationale": "Repeat purchases without a replacement modifier."},
        {"rule_id": "DME-023", "name": "PAP supplies with no PAP device on file", "type": "missing_base",
         "scope": "PAP_SUPPLY", "params": {"base_scope": "PAP", "lookback_days": 1095, "forward_days": 30},
         "confidence": "analytic", "severity": "medium", "disposition": "lead",
         "source": "Medicaid NCCI Ch. XII E.3 (accessories must match the equipment); history check is ours",
         "rationale": "Only evaluated when the data covers the full lookback. Duals may hold a Medicare-paid device."},
        {"rule_id": "DME-024", "name": "Nebulizer supplies with no nebulizer on file", "type": "missing_base",
         "scope": "NEB_SUPPLY", "params": {"base_scope": "NEBULIZER", "lookback_days": 1095, "forward_days": 30},
         "confidence": "analytic", "severity": "low", "disposition": "lead",
         "source": "Medicaid NCCI Ch. XII E.3; history check is ours",
         "rationale": "Same caveats as DME-023."},
        {"rule_id": "DME-025", "name": "Insulin pump supplies with no pump on file", "type": "missing_base",
         "scope": "PUMP_SUPPLY", "params": {"base_scope": "INSULIN_PUMP", "lookback_days": 1095, "forward_days": 30},
         "confidence": "analytic", "severity": "medium", "disposition": "lead",
         "source": "Medicaid NCCI Ch. XII E.3; history check is ours",
         "rationale": "Same caveats as DME-023."},
        {"rule_id": "DME-026", "name": "Units above the Medicaid NCCI DME MUE on one line", "type": "mue",
         "scope": None, "params": {"ref": "mue"},
         "confidence": "policy_direct", "severity": "high", "disposition": "edit_gap",
         "source": "Medicaid NCCI MUE (DME Services file); Medicaid MUEs apply per claim line",
         "rationale": "Runs only when the CMS file is supplied."},
        {"rule_id": "DME-027", "name": "Medicaid NCCI DME procedure pair on one date", "type": "ptp",
         "scope": None, "params": {"ref": "ptp"},
         "confidence": "policy_direct", "severity": "high", "disposition": "edit_gap",
         "source": "Medicaid NCCI PTP edits for DME (unique to Medicaid)",
         "rationale": "Runs only when the CMS file is supplied. Column 2 line is the hit."},
        {"rule_id": "DME-028", "name": "Service after the member's date of death", "type": "after_death",
         "scope": None, "params": {"ref": "dod"},
         "confidence": "logic", "severity": "high", "disposition": "edit_gap",
         "source": "Eligibility ends at death",
         "rationale": "Runs only when dates of death are supplied."},
        {"rule_id": "DME-029", "name": "Procedure-only modifier on DME, O&P or supplies", "type": "mod_present",
         "scope": "@EQUIPMENT, @NON_RENTABLE", "params": {"any_of": PROCEDURE_ONLY_MODS},
         "confidence": "coding_convention", "severity": "low", "disposition": "provider_pattern",
         "source": "CPT/HCPCS modifier definitions (repeat procedure, distinct procedure, components) do not describe items; 2025 list had E0601 59/76/77",
         "rationale": "A supplier who habitually appends 59 or X modifiers may be getting past pair edits."},

        # Prior authorization (EVENT_PA_NO). Tested on FFS claims only; IHS/638 providers excluded when flagged.
        {"rule_id": "PA-001", "name": "Equipment rental paid with no PA number", "type": "pa_missing", "pa_rule": True,
         "scope": "EQUIPMENT", "params": {"acq": ["RENTAL"]},
         "confidence": "policy_direct", "severity": "high", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.7: PA is required for all medical equipment and appliance rentals",
         "rationale": "Any paid FFS rental line without an authorization number."},
        {"rule_id": "PA-002", "name": "Repair paid with no PA number", "type": "pa_missing", "pa_rule": True,
         "scope": "REPAIR_LABOR", "scope_or_mods": ["RB"], "params": {},
         "confidence": "policy_direct", "severity": "medium", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.7: PA is required for all medical equipment and appliance repairs",
         "rationale": "Repair labor codes and repair parts (RB)."},
        {"rule_id": "PA-003", "name": "Supply line over $100 with no PA number", "type": "pa_missing", "pa_rule": True,
         "scope": "SUPPLY", "params": {"price": True},
         "confidence": "policy_mapped", "severity": "medium", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.7: PA for consumable medical supplies billed in excess of $100",
         "rationale": "Measured per line on the paid amount: the policy says billed, but billed can be inflated at will, and a paid "
                      "amount over $100 means billed was over $100 too. Whether the $100 is per line, per claim or per month is not "
                      "stated: mapped, not direct."},
        {"rule_id": "PA-004", "name": "Equipment or prosthetic purchase over the PA price with no PA number", "type": "pa_missing", "pa_rule": True,
         "scope": "@EQUIPMENT, @PROSTHETIC", "params": {"price": True},
         "confidence": "policy_direct", "severity": "high", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.7: PA when the price exceeds $300 (acute) or $500 (ALTCS)",
         "rationale": "Price per unit. Without an ALTCS flag the $500 threshold is used for everyone, which never over-flags."},
        {"rule_id": "PA-005", "name": "Orthotic over $300 for a member 21 or older with no PA number", "type": "pa_missing", "pa_rule": True,
         "scope": "ORTHOTIC", "params": {"price": True},
         "confidence": "policy_direct", "severity": "medium", "disposition": "edit_gap",
         "source": "AHCCCS FFS Ch. 13 p.7: orthotics need PA when the purchase price exceeds $300 for members 21 and older",
         "rationale": "Price per unit; age at service."},
        {"rule_id": "PA-006", "name": "One PA number on more than one member", "type": "pa_shared",
         "scope": None, "params": {"entity": "member_id"},
         "confidence": "logic", "severity": "high", "disposition": "provider_pattern",
         "source": "An authorization is issued for one member",
         "rationale": "Hits the lines of every member after the first one seen on that number. The guard will show if the field is reused by design."},
        {"rule_id": "PA-007", "name": "One PA number billed by more than one provider", "type": "pa_shared",
         "scope": None, "params": {"entity": "prov_id"},
         "confidence": "analytic", "severity": "medium", "disposition": "lead",
         "source": "An authorization is requested by and issued to a provider (AHCCCS FFS Ch. 8)",
         "rationale": "Hits the lines of every provider after the first one on that number. Billing and servicing IDs within one "
                      "organization can produce benign hits."},
        {"rule_id": "PA-008", "name": "One item split into lines under the PA price", "type": "pa_split", "pa_rule": True,
         "scope": "@SUPPLY, @ORTHOTIC, @EQUIPMENT, @PROSTHETIC", "params": {},
         "confidence": "analytic", "severity": "medium", "disposition": "lead",
         "source": "Medicaid NCCI Ch. XII N.2: services should not be split across dates to avoid edits; AHCCCS PA prices (Ch. 13 p.7)",
         "rationale": "Same member, provider and code; no PA on any line; each line at or under the PA price, together over it, "
                      "within the split window. Back-to-back deliveries can be benign."},
    ],
    # Scaling: first cross-category rule
    "BH_RESIDENTIAL": [
        {"rule_id": "XC-001", "name": "BH residential per diem on a nursing facility per diem day", "type": "overlap_stay",
         "scope": "BH_RES_PERDIEM", "params": {"stay": "NF"},
         "confidence": "logic", "severity": "high", "disposition": "provider_pattern",
         "source": "A member cannot occupy two 24-hour settings on the same interior day",
         "rationale": "Interior days only; transfer days never hit."},
    ],
}

CONFIDENCE_REFERRAL = {"policy_direct", "policy_mapped", "logic"}
# Rules the guard could not test (small scope) may still refer when the rule text itself is explicit.
CONFIDENCE_REFERRAL_UNTESTED = {"policy_direct", "logic"}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Helpers

# COMMAND ----------

def _expand_selector(selector, seen=None):
    """Return (exact, ranges, prefixes) for a selector string; @CLASS tokens expand recursively."""
    seen = set() if seen is None else seen
    exact, ranges, prefixes = [], [], []
    for tok in [t.strip().upper() for t in selector.split(",") if t.strip()]:
        if tok.startswith("@"):
            cid = tok[1:]
            if cid in seen:
                continue
            seen.add(cid)
            e, r, p = _expand_selector(CODE_CLASSES[cid]["codes"], seen)
            exact += e; ranges += r; prefixes += p
        elif tok.endswith("*"):
            prefixes.append(tok[:-1])
        elif "-" in tok:
            lo, hi = [x.strip() for x in tok.split("-", 1)]
            if len(lo) != len(hi) or lo[0] != hi[0]:
                raise ValueError(f"Range {tok}: ends must share the leading letter and length")
            ranges.append((lo, hi))
        else:
            exact.append(tok)
    return exact, ranges, prefixes


def class_cond(scope, col="proc"):
    """Spark condition: code column falls in the scope. Scope is a class id, '@A, @B' selector, or None (all lines)."""
    if scope is None:
        return F.lit(True)
    selector = scope if ("@" in scope or "," in scope) else f"@{scope}"
    exact, ranges, prefixes = _expand_selector(selector)
    c = F.col(col)
    conds = []
    if exact:
        conds.append(c.isin(sorted(set(exact))))
    for lo, hi in sorted(set(ranges)):
        conds.append((F.length(c) == len(lo)) & (c >= lo) & (c <= hi))
    for p in sorted(set(prefixes)):
        conds.append(c.startswith(p))
    return reduce(lambda a, b: a | b, conds) if conds else F.lit(False)


def has_any(mods):
    return F.arrays_overlap(F.col("mod_set"), F.array(*[F.lit(m) for m in mods]))


def parse_date_col(c, dtype):
    """Dates arrive as date, timestamp, 'YYYY-MM-DD', YYYYMMDD integers or M/D/YYYY. Formats are chosen by pattern
    so a bad value becomes null instead of failing the job under ANSI mode (upstream issue U7)."""
    if isinstance(dtype, (T.DateType, T.TimestampType)):
        return c.cast("date")
    s = F.regexp_replace(F.trim(c.cast("string")), r"\.0+$", "")
    return (F.when(s.rlike(r"^\d{4}-\d{2}-\d{2}"), F.to_date(F.substring(s, 1, 10), "yyyy-MM-dd"))
             .when(s.rlike(r"^\d{8}$"), F.to_date(s, "yyyyMMdd"))
             .when(s.rlike(r"^\d{1,2}/\d{1,2}/\d{4}"), F.to_date(F.regexp_extract(s, r"^(\d{1,2}/\d{1,2}/\d{4})", 1), "M/d/yyyy")))


def load_source(source, filter_sql=None):
    if source is None:
        return None
    if isinstance(source, DataFrame):
        df = source
    elif isinstance(source, str) and (source.endswith(".csv") or source.endswith(".csv.gz")):
        df = spark.read.option("header", True).option("inferSchema", False).csv(source)
    elif isinstance(source, str) and source.endswith(".parquet"):
        df = spark.read.parquet(source)
    elif isinstance(source, str) and source.startswith("/"):
        df = spark.read.format("delta").load(source)
    else:
        df = spark.table(source)
    return df.where(filter_sql) if filter_sql else df


def col_resolver(df):
    """Case-insensitive column lookup: returns the real column name, or None. Spark resolves names case-insensitively,
    but Python membership checks do not, so 'SPROV_ID' in the table must still match 'SProv_ID' in the map."""
    by_lower = {c.lower(): c for c in df.columns}
    return lambda name: by_lower.get(name.lower()) if name else None


def standardize(df, column_map, category):
    cmap = {**DEFAULT_COLUMN_MAP, **(column_map or {})}
    res = col_resolver(df)
    dtypes = {f.name: f.dataType for f in df.schema.fields}

    def src(name, cast="string"):
        s = res(cmap.get(name))
        return F.col(s).cast(cast) if s else F.lit(None).cast(cast)

    def date_src(name):
        s = res(cmap.get(name))
        return parse_date_col(F.col(s), dtypes[s]) if s else F.lit(None).cast("date")

    mod_src = [res(m) for m in (cmap.get("mods") or []) if res(m)]
    dx_src = [res(d) for d in (cmap.get("dx") or []) if res(d)]
    mods_raw = F.array(*[F.upper(F.trim(F.col(m).cast("string"))) for m in mod_src]) if mod_src \
        else F.array().cast("array<string>")
    dx1 = F.upper(F.regexp_replace(F.col(dx_src[0]).cast("string"), r"[^A-Za-z0-9]", "")) if dx_src \
        else F.lit(None).cast("string")

    out = df.select(
        src("line_id").alias("line_id"),
        F.coalesce(src("claim_id"), src("line_id")).alias("claim_id"),
        src("member_id").alias("member_id"),
        date_src("dob").alias("dob"),
        date_src("dos").alias("dos"),
        F.upper(F.trim(src("proc"))).alias("proc"),
        src("proc_desc").alias("proc_desc"),
        mods_raw.alias("_mods_raw"),
        F.trim(src("prov_id")).alias("prov_id"),
        src("prov_name").alias("prov_name"),
        src("units", "double").alias("units"),
        src("paid", "double").alias("paid"),
        dx1.alias("dx1"),
        src("enc_ind").alias("enc_ind"),
        F.upper(F.trim(src("pa_no"))).alias("pa_no"),
        src("billed", "double").alias("billed"),
        F.upper(F.trim(src("altcs"))).alias("_altcs"),
        F.upper(F.trim(src("ihs_638"))).alias("_ihs"),
    )
    truthy = ["Y", "YES", "TRUE", "1", "T"]
    placeholders = F.array(*[F.lit(p) for p in MOD_PLACEHOLDERS])
    out = (out
           .withColumn("mod_list", F.filter("_mods_raw", lambda x: x.isNotNull() & ~F.array_contains(placeholders, x)))
           .withColumn("mod_set", F.array_sort(F.array_distinct("mod_list")))
           .withColumn("mod_key", F.when(F.size("mod_set") == 0, F.lit("NONE")).otherwise(F.concat_ws(",", "mod_set")))
           .withColumn("units_eff", F.when(F.col("units") > 0, F.col("units")).otherwise(F.lit(1.0)))
           .withColumn("paid", F.coalesce(F.col("paid"), F.lit(0.0)))
           .withColumn("age", F.floor(F.months_between("dos", "dob") / 12).cast("int"))
           .withColumn("age_band", F.when(F.col("age").isNull(), "UNKNOWN")
                       .when(F.col("age") < 3, "00-02").when(F.col("age") < 6, "03-05")
                       .when(F.col("age") < 18, "06-17").when(F.col("age") < 21, "18-20")
                       .when(F.col("age") < 65, "21-64").otherwise("65+"))
           .withColumn("dx3", F.substring("dx1", 1, 3))
           .withColumn("side", F.when(has_any(["RT"]) & has_any(["LT"]), "BOTH")
                       .when(has_any(["RT"]), "RT").when(has_any(["LT"]), "LT").otherwise("NONE"))
           .withColumn("acq", F.when(has_any(RENTAL_MODS) & has_any(PURCHASE_MODS), "CONFLICT")
                       .when(has_any(RENTAL_MODS), "RENTAL").when(has_any(PURCHASE_MODS), "PURCHASE")
                       .when(has_any(REPLACE_REPAIR_MODS), "REPLACE_REPAIR").otherwise("UNSPECIFIED"))
           .withColumn("category", F.lit(category))
           .drop("_mods_raw"))
    pa_ph = F.array(*[F.lit(x) for x in PA_CONFIG["placeholders"]])
    out = (out
           .withColumn("pa_no", F.when(F.col("pa_no").isNull() | F.array_contains(pa_ph, F.col("pa_no"))
                                       | F.col("pa_no").rlike(r"^0+(\.0+)?$"), F.lit(None)).otherwise(F.col("pa_no")))
           .withColumn("has_pa", F.col("pa_no").isNotNull())
           .withColumn("altcs", F.when(F.col("_altcs").isNull(), F.lit(None).cast("boolean")).otherwise(F.col("_altcs").isin(truthy)))
           .withColumn("ihs_638", F.coalesce(F.col("_ihs").isin(truthy), F.lit(False)))
           .withColumn("line_amount", F.coalesce(F.col("billed"), F.col("paid")) if PA_CONFIG["price_basis"] == "billed"
                       else F.col("paid"))
           .withColumn("unit_amount", F.col("line_amount") / F.col("units_eff"))
           .withColumn("_thr_equip", F.when(F.col("altcs") == True, F.lit(PA_CONFIG["equipment_threshold_altcs"]))
                       .when(F.col("altcs") == False, F.lit(PA_CONFIG["equipment_threshold_acute"]))
                       .otherwise(F.lit(PA_CONFIG["equipment_threshold_unknown"])))
           # Price above which a purchase needs PA. Rentals and repairs need PA at any price (rules PA-001, PA-002).
           .withColumn("pa_price_threshold",
                       F.when(class_cond("SUPPLY"), F.lit(PA_CONFIG["supply_threshold"]))
                        .when(class_cond("ORTHOTIC") & (F.col("age") >= 21), F.lit(PA_CONFIG["orthotic_threshold_21plus"]))
                        .when((class_cond("EQUIPMENT") | class_cond("PROSTHETIC")) & (F.col("acq") != "RENTAL"), F.col("_thr_equip")))
           .drop("_altcs", "_ihs", "_thr_equip"))
    out = out.withColumn("prov_id", F.when(F.upper(F.col("prov_id")).isin("", "NA", "NAN", "NONE", "NULL"), F.lit(None))
                         .otherwise(F.col("prov_id")))
    return out.where(F.col("line_id").isNotNull() & F.col("proc").isNotNull() & F.col("dos").isNotNull()
                     & F.col("prov_id").isNotNull())


def stay_days(stay_name):
    """Interior per diem days (member_id, day) for a stay source, or None if not configured."""
    cfg = STAYS.get(stay_name) or {}
    df = load_source(cfg.get("source"), cfg.get("filter_sql"))
    if df is None:
        return None
    dtypes = {f.name: f.dataType for f in df.schema.fields}
    res = col_resolver(df)
    c_mem, c_start, c_end = res(cfg["member_id"]), res(cfg["start"]), res(cfg.get("end"))
    c_rev, c_proc = res(cfg.get("rev_cd")), res(cfg.get("proc"))
    if not c_mem or not c_start:
        raise ValueError(f"Stay source {stay_name}: member or start column not found ({cfg['member_id']}, {cfg['start']})")
    if cfg.get("include_rev_prefixes") and not c_rev:
        raise ValueError(f"Stay source {stay_name}: revenue code column {cfg.get('rev_cd')} not found, so no day would qualify")
    s = df.select(
        F.col(c_mem).cast("string").alias("member_id"),
        parse_date_col(F.col(c_start), dtypes[c_start]).alias("d0"),
        (parse_date_col(F.col(c_end), dtypes[c_end]) if c_end else F.lit(None).cast("date")).alias("d1"),
        (F.col(c_rev).cast("string") if c_rev else F.lit(None).cast("string")).alias("rev"),
        (F.upper(F.trim(F.col(c_proc).cast("string"))) if c_proc else F.lit(None).cast("string")).alias("proc"),
    ).withColumn("d1", F.coalesce("d1", "d0"))
    rev = F.lpad(F.col("rev"), 4, "0")
    if cfg.get("include_rev_prefixes"):
        s = s.where(reduce(lambda a, b: a | b, [rev.startswith(p) for p in [x.zfill(3) for x in cfg["include_rev_prefixes"]]]))
    if cfg.get("exclude_rev_prefixes"):
        s = s.where(~reduce(lambda a, b: a | b, [rev.startswith(p) for p in [x.zfill(3) for x in cfg["exclude_rev_prefixes"]]]))
    if cfg.get("include_procs"):
        s = s.where(F.col("proc").isin(cfg["include_procs"]))
    max_days = cfg.get("max_days_per_line", 62)
    s = s.where(F.datediff("d1", "d0").between(0, max_days))
    days = s.select("member_id", F.explode(F.sequence("d0", "d1")).alias("day")).distinct()
    prev = days.select("member_id", F.date_add("day", 1).alias("day"))   # day whose previous day is covered
    nxt = days.select("member_id", F.date_sub("day", 1).alias("day"))    # day whose next day is covered
    return days.join(prev, ["member_id", "day"], "left_semi").join(nxt, ["member_id", "day"], "left_semi")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Rule evaluators
# MAGIC
# MAGIC Each returns `line_id, est_excess, detail`. `est_excess` is filled only where the rule can price the problem
# MAGIC (duplicates, rental cap, MUE); otherwise dollars at issue = paid on the hit line.

# COMMAND ----------

HIT_SCHEMA = "line_id string, est_excess double, detail string"
NULL_D = F.lit(None).cast("double")


def _pa_applicable():
    cond = ~F.col("ihs_638")
    enc = PA_CONFIG.get("apply_to_enc")
    if enc:
        cond = cond & (F.col("enc_ind").isNull() | F.col("enc_ind").isin(enc))
    return cond


def _scope(L, r):
    cond = class_cond(r.get("scope"))
    if r.get("scope_or_mods"):
        cond = cond | has_any(r["scope_or_mods"])
    if r.get("pa_rule"):
        cond = cond & _pa_applicable()
    ex = (r.get("params") or {}).get("exclude_scope")
    if ex:
        cond = cond & ~class_cond(ex)
    return L.where(cond)


def ev_mod_present(L, r, ctx):
    p = r["params"]
    return (_scope(L, r).where(has_any(p["any_of"]))
            .select("line_id", NULL_D.alias("est_excess"), F.concat(F.lit("modifiers "), F.col("mod_key")).alias("detail")))


def ev_mod_absent(L, r, ctx):
    p = r["params"]
    return (_scope(L, r).where(~has_any(p["none_of"]))
            .select("line_id", NULL_D.alias("est_excess"), F.concat(F.lit("modifiers "), F.col("mod_key")).alias("detail")))


def ev_mod_conflict(L, r, ctx):
    p = r["params"]
    return (_scope(L, r).where(has_any(p["set_a"]) & has_any(p["set_b"]))
            .select("line_id", NULL_D.alias("est_excess"), F.concat(F.lit("modifiers "), F.col("mod_key")).alias("detail")))


def ev_age_range(L, r, ctx):
    p = r["params"]
    cond = F.lit(False)
    if p.get("min_age") is not None:
        cond = cond | (F.col("age") < p["min_age"])
    if p.get("max_age") is not None:
        cond = cond | (F.col("age") > p["max_age"])
    return (_scope(L, r).where(F.col("age").isNotNull() & cond)
            .select("line_id", NULL_D.alias("est_excess"), F.concat(F.lit("age at service "), F.col("age").cast("string")).alias("detail")))


def ev_units_per_day(L, r, ctx):
    p = r["params"]
    keys = ["member_id", "proc", "dos"] + (["side"] if p.get("by_side") else [])
    w = Window.partitionBy(*keys)
    s = (_scope(L, r).where(F.col("acq") != "REPLACE_REPAIR")
         .withColumn("_u", F.sum("units_eff").over(w))
         .withColumn("_nprov", F.size(F.collect_set("prov_id").over(w)))
         .where(F.col("_u") > p["max_units"]))
    return s.select("line_id",
                    (F.col("paid") * (F.col("_u") - p["max_units"]) / F.col("_u")).alias("est_excess"),
                    F.concat(F.lit("units that date "), F.col("_u").cast("int").cast("string"), F.lit(" across "),
                             F.col("_nprov").cast("string"), F.lit(" provider(s); modifiers "), F.col("mod_key")).alias("detail"))


def ev_distinct_codes_per_day(L, r, ctx):
    p = r["params"]
    base = _scope(L, r)
    keys = ["member_id", "dos"]
    if p.get("by_side"):
        base = base.where(F.col("side").isin("RT", "LT"))
        keys = keys + ["side"]
    w = Window.partitionBy(*keys)
    wr = Window.partitionBy(*keys).orderBy(F.col("paid").desc(), F.col("line_id"))
    s = (base.withColumn("_ncodes", F.size(F.collect_set("proc").over(w)))
         .withColumn("_u", F.sum("units_eff").over(w))
         .withColumn("_rn", F.row_number().over(wr))
         .withColumn("_codes", F.concat_ws("+", F.array_sort(F.collect_set("proc").over(w)))))
    cond = F.col("_ncodes") > 1
    if p.get("also_units"):
        cond = cond | (F.col("_u") > 1)
    s = s.where(cond)
    return s.select("line_id", F.when(F.col("_rn") > 1, F.col("paid")).otherwise(F.lit(0.0)).alias("est_excess"),
                    F.concat(F.lit("codes that date "), F.col("_codes")).alias("detail"))


def ev_rental_month_dup(L, r, ctx):
    s = _scope(L, r).where(F.col("acq") == "RENTAL").withColumn("_m", F.trunc("dos", "month"))
    keys = ["member_id", "proc", "_m", "side"]
    wo = Window.partitionBy(*keys).orderBy("dos", "line_id").rowsBetween(Window.unboundedPreceding, Window.currentRow)
    w = Window.partitionBy(*keys)
    s = (s.withColumn("_cum", F.sum("units_eff").over(wo))
         .withColumn("_tot", F.sum("units_eff").over(w))
         .withColumn("_nprov", F.size(F.collect_set("prov_id").over(w)))
         .where(F.col("_cum") > 1))
    excess_units = F.least(F.col("units_eff"), F.col("_cum") - 1)
    return s.select("line_id", (F.col("paid") * excess_units / F.col("units_eff")).alias("est_excess"),
                    F.concat(F.lit("rental months billed for "), F.date_format("_m", "yyyy-MM"), F.lit(": "),
                             F.col("_tot").cast("int").cast("string"), F.lit(" across "), F.col("_nprov").cast("string"), F.lit(" provider(s)")).alias("detail"))


def _purchase_benchmark(L, r):
    p = r["params"]
    bench = None
    ref = REFERENCES.get("purchase_price") or {}
    if ref.get("source") is not None:
        b = load_source(ref["source"])
        bench = b.select(F.upper(F.trim(F.col(ref["proc_col"]).cast("string"))).alias("proc"),
                         F.col(ref["price_col"]).cast("double").alias("benchmark"),
                         F.lit("fee schedule").alias("bench_src"))
    data_b = (L.where(has_any(["NU"]) & (F.col("acq") == "PURCHASE"))
              .withColumn("_ppu", F.col("paid") / F.col("units_eff"))
              .groupBy("proc").agg(F.percentile_approx("_ppu", 0.5).alias("benchmark"),
                                   F.count("*").alias("_n"), F.countDistinct("prov_id").alias("_np"))
              .where((F.col("_n") >= p["min_benchmark_lines"]) & (F.col("_np") >= p["min_benchmark_providers"]))
              .select("proc", "benchmark", F.lit("median paid NU line").alias("bench_src")))
    if bench is None:
        return data_b
    return bench.unionByName(data_b.join(bench.select("proc"), "proc", "left_anti"))


def ev_rental_cap(L, r, ctx):
    p = r["params"]
    bench = _purchase_benchmark(ctx["history"], r)
    s = _scope(L, r).where(F.col("acq") == "RENTAL")
    keys = ["member_id", "proc", "side"]
    wo = Window.partitionBy(*keys).orderBy("dos", "line_id")
    s = (s.withColumn("_gap", F.datediff("dos", F.lag("dos").over(wo)))
         .withColumn("_new", F.when(F.col("_gap").isNull() | (F.col("_gap") > p["episode_gap_days"]), 1).otherwise(0))
         .withColumn("_ep", F.sum("_new").over(wo.rowsBetween(Window.unboundedPreceding, Window.currentRow))))
    we = Window.partitionBy(*keys, "_ep").orderBy("dos", "line_id").rowsBetween(Window.unboundedPreceding, Window.currentRow)
    s = (s.withColumn("_cum", F.sum("paid").over(we))
         .withColumn("_months", F.count("*").over(we))
         .join(F.broadcast(bench), "proc", "inner")
         .where(F.col("_cum") > F.col("benchmark")))
    prev_cum = F.col("_cum") - F.col("paid")
    excess = F.when(prev_cum >= F.col("benchmark"), F.col("paid")).otherwise(F.col("_cum") - F.col("benchmark"))
    return s.select("line_id", excess.alias("est_excess"),
                    F.concat(F.lit("rental month "), F.col("_months").cast("string"), F.lit(", cumulative paid "),
                             F.format_number("_cum", 2), F.lit(" vs purchase benchmark "), F.format_number("benchmark", 2),
                             F.lit(" ("), F.col("bench_src"), F.lit(")")).alias("detail"))


def ev_rental_after_purchase(L, r, ctx):
    p = r["params"]
    rent = _scope(L, r).where(F.col("acq") == "RENTAL").select("line_id", "member_id", "proc", "dos", "paid")
    buy = (_scope(ctx["history"], r).where(F.col("acq") == "PURCHASE")
           .select("member_id", "proc", F.col("dos").alias("buy_dos"), F.col("prov_id").alias("buy_prov")))
    j = rent.join(buy, ["member_id", "proc"]).where(
        (F.datediff("dos", "buy_dos") >= p["min_gap_days"]) & (F.datediff("dos", "buy_dos") <= p["window_days"]))
    j = j.groupBy("line_id", "paid").agg(F.min("buy_dos").alias("buy_dos"), F.first("buy_prov").alias("buy_prov"))
    return j.select("line_id", F.col("paid").alias("est_excess"),
                    F.concat(F.lit("purchased "), F.date_format("buy_dos", "yyyy-MM-dd"), F.lit(" by provider "),
                             F.col("buy_prov").cast("string")).alias("detail"))


def ev_repeat_purchase(L, r, ctx):
    p = r["params"]
    hist = _scope(ctx["history"], r).where((F.col("acq") == "PURCHASE") & ~has_any(p.get("exclude_mods", [])))
    w = Window.partitionBy("member_id", "proc").orderBy("dos", "line_id")
    h = (hist.withColumn("_prev", F.lag("dos").over(w)).withColumn("_prev_prov", F.lag("prov_id").over(w))
         .where(F.col("_prev").isNotNull() & (F.datediff("dos", "_prev") <= p["window_days"])))
    h = h.join(L.select("line_id"), "line_id", "left_semi")
    return h.select("line_id", F.col("paid").alias("est_excess"),
                    F.concat(F.lit("previous purchase "), F.date_format("_prev", "yyyy-MM-dd"), F.lit(" by provider "),
                             F.col("_prev_prov").cast("string")).alias("detail"))


def ev_missing_base(L, r, ctx):
    p = r["params"]
    hist = ctx["history"]
    hist_start = hist.agg(F.min("dos")).first()[0]
    if hist_start is None:
        return spark.createDataFrame([], HIT_SCHEMA)
    acc = _scope(L, r).where(F.datediff("dos", F.lit(hist_start)) >= p["lookback_days"]) \
        .select("line_id", "member_id", "dos")
    base = hist.where(class_cond(p["base_scope"])).select("member_id", F.col("dos").alias("bdos"))
    found = acc.join(base, "member_id").where(
        (F.datediff("dos", "bdos") <= p["lookback_days"]) & (F.datediff("bdos", "dos") <= p["forward_days"])) \
        .select("line_id").distinct()
    return acc.join(found, "line_id", "left_anti").select(
        "line_id", NULL_D.alias("est_excess"),
        F.lit(f"no {p['base_scope']} line for the member in the {p['lookback_days']}-day lookback").alias("detail"))


def ev_overlap_stay(L, r, ctx):
    p = r["params"]
    days = ctx["stays"].get(p["stay"])
    if days is None:
        return None
    s = _scope(L, r).join(days.withColumnRenamed("day", "dos"), ["member_id", "dos"], "left_semi")
    return s.select("line_id", F.col("paid").alias("est_excess"),
                    F.lit(f"service date is an interior {p['stay']} per diem day for the member").alias("detail"))


def ev_mue(L, r, ctx):
    ref = REFERENCES.get("mue") or {}
    if ref.get("source") is None:
        return None
    m = (load_source(ref["source"])
         .select(F.upper(F.trim(F.col(ref["proc_col"]).cast("string"))).alias("proc"),
                 F.col(ref["value_col"]).cast("double").alias("mue")).where(F.col("mue").isNotNull()))
    s = _scope(L, r).join(F.broadcast(m), "proc").where(F.col("units") > F.col("mue"))
    return s.select("line_id", (F.col("paid") * (F.col("units") - F.col("mue")) / F.col("units")).alias("est_excess"),
                    F.concat(F.lit("units "), F.col("units").cast("int").cast("string"), F.lit(" vs MUE "), F.col("mue").cast("int").cast("string")).alias("detail"))


def ev_ptp(L, r, ctx):
    ref = REFERENCES.get("ptp") or {}
    if ref.get("source") is None:
        return None
    raw = load_source(ref["source"])
    dt = {f.name: f.dataType for f in raw.schema.fields}
    ptp = raw.select(F.upper(F.trim(F.col(ref["col1"]).cast("string"))).alias("c1"),
                     F.upper(F.trim(F.col(ref["col2"]).cast("string"))).alias("c2"),
                     F.col(ref["mod_ind"]).cast("string").alias("mod_ind"),
                     parse_date_col(F.col(ref["eff"]), dt[ref["eff"]]).alias("eff"),
                     parse_date_col(F.col(ref["del"]), dt[ref["del"]]).alias("dele"))
    a = L.select("member_id", "prov_id", "dos", F.col("proc").alias("c1")).distinct()
    b = L.select("line_id", "member_id", "prov_id", "dos", F.col("proc").alias("c2"), "mod_set", "paid")
    j = (b.join(ptp, "c2").join(a, ["member_id", "prov_id", "dos", "c1"])
         .where((F.col("dos") >= F.col("eff")) & (F.col("dele").isNull() | (F.col("dos") <= F.col("dele"))))
         .where((F.col("mod_ind") == "0") | ((F.col("mod_ind") == "1") & ~has_any(NCCI_BYPASS_MODS))))
    return j.groupBy("line_id", "paid").agg(F.concat_ws(",", F.collect_set("c1")).alias("_c1")) \
        .select("line_id", F.col("paid").alias("est_excess"), F.concat(F.lit("billed with column 1 code "), F.col("_c1")).alias("detail"))


def ev_after_death(L, r, ctx):
    ref = REFERENCES.get("dod") or {}
    if ref.get("source") is None:
        return None
    raw = load_source(ref["source"])
    dt = {f.name: f.dataType for f in raw.schema.fields}
    d = raw.select(F.col(ref["member_col"]).cast("string").alias("member_id"),
                   parse_date_col(F.col(ref["dod_col"]), dt[ref["dod_col"]]).alias("dod")).where(F.col("dod").isNotNull())
    s = _scope(L, r).join(d, "member_id").where(F.col("dos") > F.col("dod"))
    return s.select("line_id", F.col("paid").alias("est_excess"),
                    F.concat(F.lit("date of death "), F.date_format("dod", "yyyy-MM-dd")).alias("detail"))


def ev_pa_missing(L, r, ctx):
    if not ctx.get("has_pa_col"):
        return None
    p = r.get("params") or {}
    s = _scope(L, r)
    if p.get("acq"):
        s = s.where(F.col("acq").isin(p["acq"]))
    if p.get("price"):
        s = s.where(F.col("pa_price_threshold").isNotNull() & (F.col("unit_amount") > F.col("pa_price_threshold")))
    s = s.where(~F.col("has_pa"))
    detail = F.concat(F.lit("no PA number; "), F.when(F.col("pa_price_threshold").isNotNull(),
                      F.concat(F.lit("price per unit "), F.format_number("unit_amount", 2), F.lit(" vs PA threshold "),
                               F.format_number("pa_price_threshold", 0))).otherwise(F.concat(F.lit("modifiers "), F.col("mod_key"))))
    return s.select("line_id", NULL_D.alias("est_excess"), detail.alias("detail"))


def ev_pa_shared(L, r, ctx):
    if not ctx.get("has_pa_col"):
        return None
    ent = r["params"]["entity"]
    s = _scope(L, r).where(F.col("has_pa"))
    first = (s.withColumn("_r", F.row_number().over(Window.partitionBy("pa_no").orderBy("dos", "line_id")))
             .where("_r = 1").select("pa_no", F.col(ent).alias("_first"), F.col("dos").alias("_first_dos")))
    n = s.groupBy("pa_no").agg(F.countDistinct(ent).alias("_n"))
    h = (s.join(first, "pa_no").join(n, "pa_no").where((F.col("_n") > 1) & (F.col(ent) != F.col("_first"))))
    label = "member" if ent == "member_id" else "provider"
    return h.select("line_id", NULL_D.alias("est_excess"),
                    F.concat(F.lit("PA "), F.col("pa_no"), F.lit(f" first used for {label} "), F.col("_first").cast("string"),
                             F.lit(" on "), F.date_format("_first_dos", "yyyy-MM-dd"), F.lit("; "), F.col("_n").cast("string"),
                             F.lit(f" {label}s on this number")).alias("detail"))


def ev_pa_split(L, r, ctx):
    if not ctx.get("has_pa_col"):
        return None
    win = PA_CONFIG["split_window_days"]
    s = (_scope(L, r).where(F.col("pa_price_threshold").isNotNull() & ~F.col("has_pa")
                            & (F.col("line_amount") <= F.col("pa_price_threshold"))))
    keys = ["member_id", "prov_id", "proc"]
    wo = Window.partitionBy(*keys).orderBy("dos", "line_id")
    s = (s.withColumn("_gap", F.datediff("dos", F.lag("dos").over(wo)))
         .withColumn("_new", F.when(F.col("_gap").isNull() | (F.col("_gap") > win), 1).otherwise(0))
         .withColumn("_burst", F.sum("_new").over(wo.rowsBetween(Window.unboundedPreceding, Window.currentRow))))
    wb = Window.partitionBy(*keys, "_burst")
    s = (s.withColumn("_sum", F.sum("line_amount").over(wb)).withColumn("_n", F.count("*").over(wb))
         .withColumn("_d0", F.min("dos").over(wb)).withColumn("_d1", F.max("dos").over(wb))
         .where((F.col("_n") >= 2) & (F.col("_sum") > F.col("pa_price_threshold"))))
    return s.select("line_id", NULL_D.alias("est_excess"),
                    F.concat(F.col("_n").cast("string"), F.lit(" lines from "), F.date_format("_d0", "yyyy-MM-dd"), F.lit(" to "),
                             F.date_format("_d1", "yyyy-MM-dd"), F.lit(" total "), F.format_number("_sum", 2),
                             F.lit(" vs PA threshold "), F.format_number("pa_price_threshold", 0), F.lit("; no PA")).alias("detail"))


EVALUATORS = {
    "mod_present": ev_mod_present, "mod_absent": ev_mod_absent, "mod_conflict": ev_mod_conflict,
    "age_range": ev_age_range, "units_per_day": ev_units_per_day, "distinct_codes_per_day": ev_distinct_codes_per_day,
    "rental_month_dup": ev_rental_month_dup, "rental_cap": ev_rental_cap, "rental_after_purchase": ev_rental_after_purchase,
    "repeat_purchase": ev_repeat_purchase, "missing_base": ev_missing_base, "overlap_stay": ev_overlap_stay,
    "mue": ev_mue, "ptp": ev_ptp, "after_death": ev_after_death,
    "pa_missing": ev_pa_missing, "pa_shared": ev_pa_shared, "pa_split": ev_pa_split,
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Rules, guard, rarity, NOC, provider rollup

# COMMAND ----------

def materialize(df):
    """Cut the lineage so later joins plan against a small, fixed input (keeps Catalyst plans small on long rule lists).
    localCheckpoint is not available on every compute type (shared access mode and some serverless runtimes);
    there it falls back to cache plus a count, which still stops recomputation."""
    if df is None:
        return None
    try:
        return df.localCheckpoint(eager=True)
    except Exception:
        df = df.cache()
        df.count()
        return df


def run_rules(L, rules, ctx):
    """Returns (line_hits, guard). Every rule gets a guard row, including skipped ones."""
    hits, guard_rows = [], []
    for r in rules or []:
        fn = EVALUATORS[r["type"]]
        h = fn(L, r, ctx)
        scope_lines = _scope(L, r)
        meta = {k: r[k] for k in ["rule_id", "name", "type", "confidence", "severity", "disposition", "source"]}
        if h is None:
            guard_rows.append({**meta, "scope_lines": None, "hit_lines": None, "hit_line_share": None,
                               "scope_providers": None, "habit_providers": None, "habit_provider_share": None,
                               "hit_paid": None, "est_excess": None, "status": "SKIPPED",
                               "status_reason": ("no PA column in the source" if r["type"].startswith("pa_")
                                                 else "reference data or stay source not configured")})
            continue
        h = (h.dropDuplicates(["line_id"])
             .withColumn("rule_id", F.lit(r["rule_id"])))
        h = materialize(h.join(L.select("line_id", "member_id", "prov_id", "prov_name", "dos", "proc", "mod_key", "units", "paid",
                                        "enc_ind", "pa_no", "has_pa", "category"), "line_id"))
        sc = (scope_lines.groupBy("prov_id").agg(F.count("*").alias("n"))
              .join(h.groupBy("prov_id").agg(F.count("*").alias("k")), "prov_id", "left").fillna(0, ["k"]))
        big = (F.col("n") >= GUARD_MIN_SCOPE_LINES)
        g = sc.agg(F.sum("n").alias("scope_lines"), F.sum("k").alias("hit_lines"),
                   F.count("*").alias("all_providers"),
                   F.sum(F.when(F.col("k") > 0, 1).otherwise(0)).alias("any_hit_providers"),
                   F.sum(F.when(big, 1).otherwise(0)).alias("scope_providers"),
                   F.sum(F.when(big & (F.col("k") / F.col("n") >= GUARD_CONVENTION_RATE), 1).otherwise(0)).alias("habit_providers")
                   ).first()
        money = h.agg(F.sum("paid").alias("hp"), F.sum("est_excess").alias("ex")).first()
        scope_n, hit_n = int(g["scope_lines"] or 0), int(g["hit_lines"] or 0)
        sp, hp = int(g["scope_providers"] or 0), int(g["habit_providers"] or 0)
        n_all, n_hit = int(g["all_providers"] or 0), int(g["any_hit_providers"] or 0)
        ls = hit_n / scope_n if scope_n else None
        ps = hp / sp if sp else None
        if scope_n == 0:
            status, why = "NO_DATA", "no lines in scope"
        elif hit_n == 0:
            status, why = "NO_HITS", "no lines broke the rule"
        elif n_all < GUARD_MIN_PROVIDERS:
            status, why = "UNTESTED", f"only {n_all} provider(s) bill in scope; the guard cannot tell a habit from a violation"
        elif ps is not None and ps > GUARD_PROVIDER_SHARE:
            status, why = "SUSPECT", (f"{ps:.0%} of providers with {GUARD_MIN_SCOPE_LINES}+ in-scope lines break it on "
                                      f"{GUARD_CONVENTION_RATE:.0%}+ of their lines: likely local convention or a wrong rule")
        elif ls is not None and ls > GUARD_LINE_SHARE and n_hit >= 2:
            status, why = "SUSPECT", f"{ls:.0%} of in-scope lines hit across {n_hit} providers: likely local convention or a wrong rule"
        else:
            status, why = "ACTIVE", "rare relative to how the population bills"
        guard_rows.append({**meta, "scope_lines": scope_n, "hit_lines": hit_n, "hit_line_share": ls,
                           "scope_providers": sp, "habit_providers": hp, "habit_provider_share": ps,
                           "hit_paid": float(money["hp"] or 0), "est_excess": float(money["ex"]) if money["ex"] is not None else None,
                           "status": status, "status_reason": why})
        hits.append(h.withColumn("confidence", F.lit(r["confidence"])).withColumn("severity", F.lit(r["severity"]))
                    .withColumn("disposition", F.lit(r["disposition"])).withColumn("rule_status", F.lit(status)))
    guard_schema = T.StructType([
        T.StructField(c, t, True) for c, t in [
            ("rule_id", T.StringType()), ("name", T.StringType()), ("type", T.StringType()), ("confidence", T.StringType()),
            ("severity", T.StringType()), ("disposition", T.StringType()), ("source", T.StringType()),
            ("scope_lines", T.LongType()), ("hit_lines", T.LongType()), ("hit_line_share", T.DoubleType()),
            ("scope_providers", T.LongType()), ("habit_providers", T.LongType()), ("habit_provider_share", T.DoubleType()),
            ("hit_paid", T.DoubleType()), ("est_excess", T.DoubleType()), ("status", T.StringType()), ("status_reason", T.StringType())]])
    guard = spark.createDataFrame(guard_rows, guard_schema) if guard_rows else spark.createDataFrame([], guard_schema)
    line_hits = reduce(lambda a, b: a.unionByName(b), hits) if hits else None
    if line_hits is not None:
        line_hits = materialize(line_hits.withColumn("dollars_at_issue", F.coalesce("est_excess", "paid")))
    return line_hits, materialize(guard)


def conditional_rarity(L, context_col, attr_col):
    """Leave-one-provider-out, smoothed share of `attr` among the code's lines.
    p_hat = (N_ca - n_pca + alpha / K_c) / (N_c - n_pc + alpha); rarity = -log10(p_hat)."""
    g = L.groupBy(context_col, attr_col, "prov_id").agg(F.count("*").alias("n_pca"), F.sum("paid").alias("paid_pca"))
    ca = g.groupBy(context_col, attr_col).agg(F.sum("n_pca").alias("N_ca"), F.countDistinct("prov_id").alias("prov_ca"))
    c = g.groupBy(context_col).agg(F.sum("n_pca").alias("N_c"), F.countDistinct(attr_col).alias("K_c"))
    pc = g.groupBy(context_col, "prov_id").agg(F.sum("n_pca").alias("n_pc"))
    x = (g.join(ca, [context_col, attr_col]).join(c, context_col).join(pc, [context_col, "prov_id"])
         .withColumn("N_c_lopo", F.col("N_c") - F.col("n_pc"))
         .withColumn("N_ca_lopo", F.col("N_ca") - F.col("n_pca"))
         .withColumn("other_providers", F.col("prov_ca") - 1)
         .withColumn("p_hat", (F.col("N_ca_lopo") + F.lit(RARITY_ALPHA) / F.col("K_c")) / (F.col("N_c_lopo") + F.lit(RARITY_ALPHA)))
         .withColumn("rarity", -F.log10("p_hat"))
         .withColumn("is_rare", (F.col("N_c_lopo") >= RARITY_MIN_SUPPORT) & (F.col("p_hat") < RARITY_MAX_P)
                     & (F.col("other_providers") <= RARITY_MAX_OTHER_PROVIDERS)))
    return x.select(F.lit(context_col).alias("context"), F.col(context_col).alias("context_value"),
                    F.lit(attr_col).alias("attribute"), F.col(attr_col).cast("string").alias("attribute_value"),
                    "prov_id", "n_pca", "paid_pca", "N_c", "N_c_lopo", "N_ca_lopo", "other_providers", "p_hat", "rarity", "is_rare")


def run_rarity(L, contexts):
    parts = [conditional_rarity(L, c, a) for c, a in contexts or []]
    return reduce(lambda a, b: a.unionByName(b), parts) if parts else None


def provider_base(L):
    return L.groupBy("category", "prov_id").agg(
        F.first("prov_name", ignorenulls=True).alias("prov_name"), F.count("*").alias("lines"),
        F.countDistinct("claim_id").alias("claims"), F.countDistinct("member_id").alias("members"),
        F.sum("paid").alias("paid"))


def _pctl(df, value_col, partition_cols, peer_cond):
    """Percentile among peers only; non-peers get null."""
    peers = df.where(peer_cond)
    w = Window.partitionBy(*partition_cols).orderBy(F.col(value_col))
    ranked = peers.withColumn(f"{value_col}_pctl", F.percent_rank().over(w)).select(
        *partition_cols, "prov_id", f"{value_col}_pctl")
    return df.join(ranked, partition_cols + ["prov_id"], "left")


def _wilson_lower(k, n, z):
    """Lower Wilson score bound of a proportion k/n."""
    p = k / n
    z2 = z * z
    return (p + z2 / (2 * n) - z * F.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / (1 + z2 / n)


def provider_findings(L, line_hits, guard, rules, base):
    """Long table: one row per provider and rule with hits, plus rarity and NOC rows."""
    if line_hits is None:
        return None
    scope_parts = []
    for r in rules or []:
        scope_parts.append(_scope(L, r).groupBy("prov_id").agg(F.count("*").alias("scope_lines"))
                           .withColumn("rule_id", F.lit(r["rule_id"])))
    scope = reduce(lambda a, b: a.unionByName(b), scope_parts)
    agg = line_hits.groupBy("category", "prov_id", "rule_id").agg(
        F.count("*").alias("hits"), F.countDistinct("member_id").alias("hit_members"),
        F.sum("paid").alias("hit_paid"), F.sum("dollars_at_issue").alias("dollars_at_issue"),
        # Context for the reader: an authorized line moves the question from the supplier to the authorization.
        F.avg(F.col("has_pa").cast("double")).alias("share_of_hits_with_pa"))
    f = (agg.join(scope, ["prov_id", "rule_id"], "left")
         .join(guard.select("rule_id", "name", "confidence", "severity", "disposition", F.col("status").alias("rule_status"),
                            F.col("hit_line_share").alias("population_rate")), "rule_id")
         .join(base.select("prov_id", "lines", "paid"), "prov_id", "left")
         .withColumn("hit_rate", F.col("hits") / F.col("scope_lines"))
         .withColumn("lift", F.col("hit_rate") / F.col("population_rate"))
         .withColumn("hit_rate_lower", _wilson_lower(F.col("hits"), F.col("scope_lines"), LEAD_Z))
         .withColumn("lift_lower", F.col("hit_rate_lower") / F.col("population_rate"))
         .withColumn("is_peer", F.col("lines") >= PEER_MIN_LINES))
    # peer percentile of hit rate among providers with in-scope lines (zero-hit providers included)
    allp = (scope.join(base.select("prov_id", "lines"), "prov_id")
            .join(agg.select("prov_id", "rule_id", "hits"), ["prov_id", "rule_id"], "left").fillna(0, ["hits"])
            .withColumn("hit_rate", F.col("hits") / F.col("scope_lines"))
            .where((F.col("lines") >= PEER_MIN_LINES) & (F.col("scope_lines") >= GUARD_MIN_SCOPE_LINES)))
    allp = allp.withColumn("hit_rate_pctl", F.percent_rank().over(Window.partitionBy("rule_id").orderBy("hit_rate")))
    return f.join(allp.select("prov_id", "rule_id", "hit_rate_pctl"), ["prov_id", "rule_id"], "left")


def rarity_provider(L, rarity, base):
    if rarity is None:
        return None
    rare = rarity.where("is_rare")
    agg = rare.groupBy("prov_id").agg(
        F.sum("n_pca").alias("rare_lines"), F.sum("paid_pca").alias("rare_paid"),
        F.countDistinct("context", "context_value", "attribute", "attribute_value").alias("rare_patterns"),
        F.max_by(F.concat_ws(" ", "context_value", "attribute", "attribute_value"), "paid_pca").alias("top_rare_pattern"))
    x = (base.join(agg, "prov_id", "left").fillna(0, ["rare_lines", "rare_paid", "rare_patterns"])
         .withColumn("rare_paid_share", F.when(F.col("paid") > 0, F.col("rare_paid") / F.col("paid")).otherwise(0.0))
         .withColumn("rare_line_share", F.col("rare_lines") / F.col("lines")))
    return _pctl(x, "rare_paid_share", ["category"], F.col("lines") >= PEER_MIN_LINES)


def noc_provider(L, noc_class, base):
    if not noc_class:
        return None
    band = PA_CONFIG["near_threshold_band"]
    thr = F.col("pa_price_threshold")
    near = thr.isNotNull() & (F.col("unit_amount") >= thr * band) & (F.col("unit_amount") <= thr) & ~F.col("has_pa")
    at_or_above = thr.isNotNull() & (F.col("unit_amount") >= thr * band)
    n = L.where(class_cond(noc_class)).groupBy("prov_id").agg(
        F.count("*").alias("noc_lines"), F.sum("paid").alias("noc_paid"),
        F.percentile_approx("paid", 0.5).alias("noc_median_paid_line"),
        F.sum(near.cast("int")).alias("noc_near_pa_lines"), F.sum(at_or_above.cast("int")).alias("noc_band_lines"))
    x = (base.join(n, "prov_id", "left").fillna(0, ["noc_lines", "noc_paid", "noc_near_pa_lines", "noc_band_lines"])
         .withColumn("noc_near_pa_share", F.when(F.col("noc_band_lines") >= 5, F.col("noc_near_pa_lines") / F.col("noc_band_lines")))
         .withColumn("noc_paid_share", F.when(F.col("paid") > 0, F.col("noc_paid") / F.col("paid")).otherwise(0.0))
         .withColumn("noc_line_share", F.col("noc_lines") / F.col("lines")))
    return _pctl(x, "noc_paid_share", ["category"], F.col("lines") >= PEER_MIN_LINES)


def provider_summary(base, findings, rare_p, noc_p):
    s = base.withColumn("low_volume", F.col("lines") < PEER_MIN_LINES)
    if findings is not None:
        usable = ((F.col("rule_status") == "ACTIVE")
                  | ((F.col("rule_status") == "UNTESTED") & F.col("confidence").isin(*CONFIDENCE_REFERRAL_UNTESTED)))
        fa = findings.where(usable)
        high = ((F.coalesce(F.col("hit_rate_pctl"), F.lit(0.0)) >= PEER_HIGH_PCTL)
                & (F.coalesce(F.col("lift_lower"), F.lit(0.0)) >= LEAD_MIN_LIFT))
        t1 = fa.where(F.col("confidence").isin(*CONFIDENCE_REFERRAL) & (F.col("hits") >= TIER1_MIN_HITS)
                      & ((F.col("dollars_at_issue") >= TIER1_MIN_DOLLARS) | high))
        t2 = fa.where((F.col("confidence") == "coding_convention") & (F.col("hits") >= TIER2_MIN_HITS) & high)
        t3 = fa.where((F.col("confidence") == "analytic") & (F.col("hits") >= TIER1_MIN_HITS) & high)
        def roll(df, name):
            return df.groupBy("prov_id").agg(
                F.concat_ws("; ", F.collect_list(F.concat(F.col("rule_id"), F.lit(" "), F.col("name"), F.lit(" ("),
                                                          F.col("hits").cast("string"), F.lit(" lines, $"), F.format_number("dollars_at_issue", 0), F.lit(")")))).alias(f"{name}_rules"),
                F.sum("dollars_at_issue").alias(f"{name}_dollars"))
        s = s.join(roll(t1, "t1"), "prov_id", "left").join(roll(t2, "t2"), "prov_id", "left").join(roll(t3, "t3"), "prov_id", "left")
        tot = fa.groupBy("prov_id").agg(F.sum("dollars_at_issue").alias("active_rule_dollars"),
                                        F.countDistinct("rule_id").alias("active_rules_hit"))
        s = s.join(tot, "prov_id", "left")
    else:
        for c in ["t1_rules", "t2_rules", "t3_rules"]:
            s = s.withColumn(c, F.lit(None).cast("string"))
        for c in ["t1_dollars", "t2_dollars", "t3_dollars", "active_rule_dollars"]:
            s = s.withColumn(c, F.lit(None).cast("double"))
        s = s.withColumn("active_rules_hit", F.lit(None).cast("long"))
    if rare_p is not None:
        s = s.join(rare_p.select("prov_id", "rare_lines", "rare_paid", "rare_paid_share", "rare_paid_share_pctl",
                                 "rare_patterns", "top_rare_pattern"), "prov_id", "left")
    if noc_p is not None:
        s = s.join(noc_p.select("prov_id", "noc_lines", "noc_paid", "noc_paid_share", "noc_paid_share_pctl",
                                "noc_band_lines", "noc_near_pa_share"), "prov_id", "left")
    lead_rare = (F.col("rare_paid_share_pctl") >= PEER_HIGH_PCTL) & (F.col("rare_lines") >= 3) if rare_p is not None else F.lit(False)
    lead_noc = (((F.col("noc_paid_share_pctl") >= PEER_HIGH_PCTL) & (F.col("noc_lines") >= 3) & (F.col("noc_paid_share") >= NOC_MIN_PAID_SHARE))
                | (F.col("noc_near_pa_share") >= NOC_NEAR_PA_MIN_SHARE)) if noc_p is not None else F.lit(False)
    s = s.withColumn("referral_tier",
                     F.when(F.col("t1_rules").isNotNull(), "1 policy finding")
                      .when(F.col("t2_rules").isNotNull(), "2 coding pattern")
                      .when(F.col("t3_rules").isNotNull() | F.coalesce(lead_rare, F.lit(False)) | F.coalesce(lead_noc, F.lit(False)), "3 lead")
                      .otherwise(None))
    return s


def edit_gap_summary(line_hits, guard):
    if line_hits is None:
        return None
    by_rule = line_hits.groupBy("category", "rule_id", "enc_ind").agg(
        F.count("*").alias("paid_lines"), F.sum("paid").alias("paid"), F.sum("dollars_at_issue").alias("dollars_at_issue"),
        F.countDistinct("prov_id").alias("providers"), F.countDistinct("member_id").alias("members"))
    top = (line_hits.groupBy("rule_id", "prov_id", "prov_name").agg(F.sum("paid").alias("pp"))
           .withColumn("_r", F.row_number().over(Window.partitionBy("rule_id").orderBy(F.col("pp").desc())))
           .where("_r <= 5").groupBy("rule_id")
           .agg(F.concat_ws("; ", F.collect_list(F.concat(F.coalesce("prov_name", "prov_id"), F.lit(" $"), F.format_number("pp", 0)))).alias("top_providers")))
    return (by_rule.join(top, "rule_id", "left")
            .join(guard.select("rule_id", "name", "confidence", "disposition", "status", "source"), "rule_id")
            .orderBy(F.col("dollars_at_issue").desc()))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Run

# COMMAND ----------

def registry_frames():
    rows = []
    for pack, rules in RULES.items():
        for r in rules:
            rows.append({"pack": pack, "rule_id": r["rule_id"], "name": r["name"], "type": r["type"],
                         "scope": r.get("scope") or "all lines", "params": str(r.get("params")),
                         "confidence": r["confidence"], "severity": r["severity"], "disposition": r["disposition"],
                         "source": r["source"], "rationale": r["rationale"]})
    classes = [{"class_id": k, "codes": v["codes"], "desc": v["desc"], "source": v["source"]} for k, v in CODE_CLASSES.items()]
    return spark.createDataFrame(rows), spark.createDataFrame(classes)


def run_category(name, cfg, history_frames, stays):
    raw = load_source(cfg["source"], cfg.get("filter_sql"))
    if raw is None:
        print(f"[{name}] no source configured; skipped")
        return None
    L = materialize(standardize(raw, cfg.get("column_map"), name))
    hist_list = [history_frames[c] for c in cfg.get("history_categories", []) if c in history_frames] or [L]
    history = materialize(reduce(lambda a, b: a.unionByName(b), hist_list).dropDuplicates(["line_id"]))
    cmap = {**DEFAULT_COLUMN_MAP, **(cfg.get("column_map") or {})}
    has_pa_col = col_resolver(raw)(cmap.get("pa_no")) is not None
    print(f"[{name}] prior authorization column: {cmap.get('pa_no') if has_pa_col else 'NOT FOUND, so PA rules are skipped'}")
    ctx = {"history": history, "stays": stays, "has_pa_col": has_pa_col}
    rules = RULES.get(cfg.get("rules")) if cfg.get("rules") else []
    line_hits, guard = run_rules(L, rules, ctx)
    base = materialize(provider_base(L))
    rarity = materialize(run_rarity(L, cfg.get("rarity_contexts")))
    findings = materialize(provider_findings(L, line_hits, guard, rules, base)) if rules else None
    rare_p = materialize(rarity_provider(L, rarity, base))
    noc_p = materialize(noc_provider(L, cfg.get("noc_class"), base))
    summary = materialize(provider_summary(base, findings, rare_p, noc_p))
    gaps = materialize(edit_gap_summary(line_hits, guard))
    rarity_lines = None
    if rarity is not None:
        rare_keys = rarity.where("is_rare")
        parts = []
        for c, a in cfg.get("rarity_contexts") or []:
            k = rare_keys.where((F.col("context") == c) & (F.col("attribute") == a)).select(
                F.col("context_value").alias(c), F.col("attribute_value").alias(a), "prov_id", "p_hat", "rarity", "other_providers",
                F.lit(f"{c}|{a}").alias("pattern_type"))
            parts.append(L.withColumn(a, F.col(a).cast("string")).join(k, [c, a, "prov_id"]).select(
                "line_id", "category", "prov_id", "prov_name", "member_id", "dos", "proc", "mod_key", "dx3", "age_band", "paid",
                "pattern_type", "p_hat", "rarity", "other_providers"))
        rarity_lines = materialize(reduce(lambda x, y: x.unionByName(y), parts)) if parts else None
    return {"lines": L, "line_hits": line_hits, "rule_guard": guard, "provider_findings": findings,
            "provider_summary": summary, "edit_gaps": gaps, "rarity_lines": rarity_lines, "rarity_patterns": rarity}


def write_outputs(results):
    if not OUTPUT_SCHEMA:
        return
    for cat, res in results.items():
        if res is None:
            continue
        for key in ["line_hits", "rule_guard", "provider_findings", "provider_summary", "edit_gaps", "rarity_lines"]:
            df = res.get(key)
            if df is None:
                continue
            (df.withColumn("run_id", F.lit(RUN_ID)).withColumn("category", F.lit(cat))
             .write.mode(WRITE_MODE).option("overwriteSchema" if WRITE_MODE == "overwrite" else "mergeSchema", "true")
             .saveAsTable(f"{OUTPUT_SCHEMA}.{OUTPUT_PREFIX}{cat.lower()}_{key}"))
    rules_df, classes_df = registry_frames()
    rules_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{OUTPUT_SCHEMA}.{OUTPUT_PREFIX}registry_rules")
    classes_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{OUTPUT_SCHEMA}.{OUTPUT_PREFIX}registry_classes")


def run_all(categories=None):
    categories = categories or CATEGORIES
    stays = {k: stay_days(k) for k in STAYS}
    stays = {k: materialize(v) for k, v in stays.items()}
    history_frames, results = {}, {}
    for name, cfg in categories.items():
        if not cfg.get("enabled"):
            continue
        raw = load_source(cfg["source"], cfg.get("filter_sql"))
        if raw is not None:
            history_frames[name] = standardize(raw, cfg.get("column_map"), name)
    for name, cfg in categories.items():
        if not cfg.get("enabled"):
            continue
        results[name] = run_category(name, cfg, history_frames, stays)
    write_outputs(results)
    return results

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Pre-flight check
# MAGIC
# MAGIC A mapped column that does not exist becomes null without an error (an empty modifier list, for example, would make
# MAGIC every equipment line look like it has no modifier). This cell lists every mapping, stops the run if a critical
# MAGIC column is missing, and prints the facts you need to confirm settings: ENC_CLM_IND values, PA coverage, top modifiers.

# COMMAND ----------

CRITICAL_COLUMNS = ["line_id", "member_id", "dos", "proc", "prov_id", "paid", "mods"]
CATEGORY_CHECK_COL = "COS_DESC"
SHARED_SOURCE = "main.prod_input.all_paid_services"   # a category pointing here must have a filter_sql   # printed per category, so a missing or wrong filter shows up as mixed categories


def preflight(categories=None):
    categories = categories or CATEGORIES
    ok = True
    for name, cfg in categories.items():
        if not cfg.get("enabled"):
            continue
        print(f"===== {name} =====")
        raw = load_source(cfg["source"], cfg.get("filter_sql"))
        if raw is None:
            print("  no source configured"); ok = False; continue
        cat_ok = True
        cmap = {**DEFAULT_COLUMN_MAP, **(cfg.get("column_map") or {})}
        res = col_resolver(raw)
        if isinstance(cfg["source"], str) and cfg["source"] == SHARED_SOURCE and not cfg.get("filter_sql"):
            print(f"  STOP: source is the shared table {SHARED_SOURCE} with no filter_sql, so every claim category "
                  f"would run as {name}")
            ok = False
            continue
        for k, v in cmap.items():
            names = [x for x in (v if isinstance(v, list) else [v]) if x]
            if not names:
                print(f"  {k:10s} (not mapped)")
                continue
            missing = [x for x in names if res(x) is None]
            print(f"  {k:10s} {', '.join(names):45s} {'ok' if not missing else 'MISSING: ' + ', '.join(missing)}")
            if missing and k in CRITICAL_COLUMNS:
                ok = cat_ok = False
        if not cat_ok:
            continue
        L = standardize(raw, cfg.get("column_map"), name)
        n_raw = raw.count()
        for col_name, wanted in (cfg.get("expected_values") or {}).items():
            c = res(col_name)
            if c is None:
                print(f"  {col_name}: column not found"); continue
            found = {r[0] for r in raw.select(F.upper(F.trim(F.col(c)))).distinct().collect()}
            none = [w for w in wanted if w.upper().strip() not in found]
            print(f"  {col_name}: {len(wanted) - len(none)} of {len(wanted)} listed values found"
                  + (f"; NO LINES for {none} (check spelling)" if none else ""))
        if res(CATEGORY_CHECK_COL):
            cos = raw.groupBy(res(CATEGORY_CHECK_COL)).count().orderBy(F.col("count").desc()).limit(8).collect()
            print(f"  {CATEGORY_CHECK_COL} in this category: " + "; ".join(f"{r[0]} {r['count']:,}" for r in cos)
                  + ("" if len(cos) == 1 else "   <- more than one value: check filter_sql"))
        st = L.agg(F.count("*").alias("n"), F.min("dos").alias("d0"), F.max("dos").alias("d1"),
                   F.countDistinct("prov_id").alias("provs"), F.countDistinct("member_id").alias("members"),
                   F.sum("paid").alias("paid"), F.avg(F.col("has_pa").cast("double")).alias("pa_share"),
                   F.avg((F.size("mod_set") == 0).cast("double")).alias("no_mod_share"),
                   F.avg(F.col("age").isNull().cast("double")).alias("no_age_share")).first()
        print(f"  lines {st['n']:,} of {n_raw:,} kept (dropped: no line id, provider id, code or parseable service date)")
        print(f"  service dates {st['d0']} to {st['d1']}; providers {st['provs']:,}; members {st['members']:,}; paid ${st['paid']:,.0f}")
        print(f"  lines with a PA number {st['pa_share']:.1%}; lines with no modifier {st['no_mod_share']:.1%}; "
              f"lines with no age {st['no_age_share']:.1%}")
        if st["n"] < 0.95 * n_raw:
            print("  WARNING: more than 5% of lines dropped; check the service date format")
        enc = L.groupBy("enc_ind").agg(F.count("*").alias("lines"), F.avg(F.col("has_pa").cast("double")).alias("pa")).collect()
        print("  ENC_CLM_IND values (PA rules test " + str(PA_CONFIG["apply_to_enc"]) + "): " +
              "; ".join(f"{r['enc_ind']}: {r['lines']:,} lines, {r['pa']:.0%} with PA" for r in enc))
        top = (L.select(F.explode("mod_set").alias("m")).groupBy("m").count().orderBy(F.col("count").desc()).limit(12).collect())
        print("  top modifiers: " + ", ".join(f"{r['m']} {r['count']:,}" for r in top))
    for sname, scfg in STAYS.items():
        if scfg.get("source") is None:
            print(f"[stay {sname}] not configured: rules that use it are skipped")
            continue
        days = stay_days(sname)
        print(f"[stay {sname}] {days.count():,} interior member days")
    for rname, rcfg in REFERENCES.items():
        print(f"[reference {rname}] {'configured' if rcfg.get('source') is not None else 'not configured: its rule is skipped'}")
    print("PRE-FLIGHT " + ("PASSED" if ok else "FAILED: see the STOP or MISSING lines above"))
    return ok

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. CSV export
# MAGIC
# MAGIC One file per output and category, named `<prefix><category>_<output>_<RUN_ID>.csv`, in EXPORT_DIR.
# MAGIC Up to 1,000,000 rows go through pandas. Above that, a Volume path gets one Spark-written file; a Workspace
# MAGIC path (Spark cannot write there) is streamed to the driver in batches. Workspace folders have size limits,
# MAGIC so very large exports belong in a Volume.

# COMMAND ----------

import csv
import os


def save_csv(df, name, max_rows_pandas=1_000_000, batch_rows=100_000):
    n = df.count()
    path = f"{EXPORT_DIR}/{name}.csv"
    os.makedirs(EXPORT_DIR, exist_ok=True)
    if n <= max_rows_pandas:
        df.toPandas().to_csv(path, index=False)
    elif EXPORT_DIR.startswith("/Volumes"):
        tmp = f"{EXPORT_DIR}/_tmp_{name}"
        df.coalesce(1).write.mode("overwrite").option("header", True).csv(tmp)
        part = [f.path for f in dbutils.fs.ls(tmp) if f.name.startswith("part-")][0]  # noqa: F821
        dbutils.fs.cp(part, path)                                                      # noqa: F821
        dbutils.fs.rm(tmp, recurse=True)                                               # noqa: F821
    else:
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(df.columns)
            batch = []
            for row in df.toLocalIterator():
                batch.append(list(row))
                if len(batch) >= batch_rows:
                    w.writerows(batch)
                    batch = []
            w.writerows(batch)
    print(f"{name}: {n:,} rows saved to {path}")
    return path


def export_results(results, keys=None):
    keys = keys or EXPORT_KEYS
    saved = []
    for cat, res in results.items():
        if res is None:
            continue
        for key in keys:
            df = res.get(key)
            if df is None or (key == "rule_guard" and res.get("line_hits") is None):
                continue   # no rules ran for this category, so there is no rule status to export
            saved.append(save_csv(df, f"{OUTPUT_PREFIX}{cat.lower()}_{key}_{RUN_ID}"))
    return saved

# COMMAND ----------

if globals().get("RUN_PIPELINE", True):
    if not preflight():
        raise RuntimeError("Pre-flight failed; see the column report above")
    RESULTS = run_all()
    for cat, res in RESULTS.items():
        if res is None:
            continue
        print(f"===== {cat} =====")
        if res["line_hits"] is not None:
            display(res["rule_guard"].select("rule_id", "name", "confidence", "status", "scope_lines", "hit_lines",
                                             "hit_line_share", "habit_provider_share", "hit_paid", "est_excess", "status_reason"))
        if res["edit_gaps"] is not None:
            display(res["edit_gaps"])
        display(res["provider_summary"].where(F.col("referral_tier").isNotNull())
                .orderBy("referral_tier", F.col("active_rule_dollars").desc_nulls_last()))
    if EXPORT_CSV:
        export_results(RESULTS)
