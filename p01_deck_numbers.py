# Databricks notebook source
# MAGIC %md
# MAGIC # p01 · Numbers for the AHCCCS progress deck (read only; CPU cluster with Unity Catalog)
# MAGIC
# MAGIC Reads the latest knowledge base build, the investigator tables, the latest detection run and the paid claims, and
# MAGIC prints every number the deck uses. It writes nothing. Counts only: no member or provider id is printed.
# MAGIC
# MAGIC Run after d02 (and 07 if a build ran since). Send back a screenshot of each section, 1 to 10.
# MAGIC
# MAGIC | Section | Deck slide |
# MAGIC |---|---|
# MAGIC | 1 Lines read (must equal d02's lines_read) | 7 |
# MAGIC | 2 Knowledge base build | 4 |
# MAGIC | 3 Rules in force (editions merged: a rule counts once) | 4 |
# MAGIC | 4 Approved rules that run in claim checks, and why the others do not | 4, 9 |
# MAGIC | 5 Coverage of paid dollars, and behavioral health codes with no rule | 4 |
# MAGIC | 6 Review outcomes, by reviewer | 5 |
# MAGIC | 7 Where sources differ (open conflicts) | 8 |
# MAGIC | 8 Policy update review (changes between editions) | 8 |
# MAGIC | 9 Editions held | 4 |
# MAGIC | 10 Latest detection run, grouped as on the deck, and one example flag | 6, 7 |

# COMMAND ----------

# MAGIC %run ./_settings

# COMMAND ----------

import pandas as pd

from pie_kb import detect as DT
from pie_kb.io.store import open_store

CLAIMS = "main.prod_input.all_data_C_A"
SINCE = "2026-04-01"            # as d02
UNTIL = None                    # as d02 (None: the last date in the claims)
FORMS = ("A",)                  # as d02: professional lines
WHERE = "CLM_TYP = 'F'"         # as d02: fee-for-service
AS_OF = None                    # "in force" on this date (ISO); None: the last service date in the lines read
B2_SOURCE = "A1"                # the B2 matrix: a code on it counts as behavioral health here
TOP = 15

T, BI = config.table, config.bi_table  # noqa: F821
store = open_store(spark)  # noqa: F821
current = store.read("records_current")
build_id = current[0]["build_id"] if current else None
last_build = spark.sql(f"SELECT build_id, built_at, pie_version FROM {T('build_log')} "  # noqa: F821
                       "ORDER BY built_at DESC LIMIT 1").collect()
runs = spark.sql(f"SELECT run_id, run_at, pie_version FROM {T('detect_runs')} "  # noqa: F821
                 "ORDER BY run_at DESC LIMIT 1").collect()
run_id = runs[0]["run_id"] if runs else None
print(f"PIE {config.PIE_VERSION} | knowledge base build {build_id} | latest build_log row "  # noqa: F821
      f"{last_build[0]['build_id'] if last_build else None} | latest detection run {run_id} "
      f"({runs[0]['pie_version'] if runs else None})")
if last_build and last_build[0]["build_id"] != build_id:
    print("NOTE: kb_records_current is not from the latest build_log row: run 07 again before this notebook")

# COMMAND ----------

# MAGIC %md ## 1 · Lines read (the same lines as d02: one row per claim line, net units and paid above zero)

# COMMAND ----------

c = DT.COLUMNS
s = lambda col: f"trim(CAST({col} AS STRING))"  # noqa: E731
forms_sql = ", ".join(f"'{f}'" for f in FORMS)
dates = f" AND to_date({c['dos']}) >= DATE'{SINCE}'" + (f" AND to_date({c['dos']}) <= DATE'{UNTIL}'" if UNTIL else "")
days = spark.sql(f"""
    SELECT code, dos, count(*) AS lines, sum(paid) AS paid FROM (
      SELECT max(upper({s(c['code'])})) AS code, max(to_date({c['dos']})) AS dos,
             sum(CAST({c['units']} AS DOUBLE)) AS units, sum(CAST({c['paid']} AS DOUBLE)) AS paid
      FROM {CLAIMS}
      WHERE upper({s(c['form'])}) IN ({forms_sql}){dates} AND ({WHERE})
      GROUP BY {s(c['claim'])}, {s(c['line'])})
    WHERE units > 0 AND paid > 0 AND dos IS NOT NULL AND code IS NOT NULL
    GROUP BY code, dos""")  # noqa: F821
try:
    days = days.localCheckpoint()
except Exception:  # noqa: BLE001  (shared access mode refuses checkpoints)
    days = days.cache()
days.createOrReplaceTempView("p01_days")
tot = spark.sql("""SELECT sum(lines) AS lines, round(sum(paid), 2) AS paid, count(DISTINCT code) AS codes,
                          min(dos) AS first_dos, max(dos) AS last_dos FROM p01_days""").collect()[0].asDict()  # noqa: F821
AS_OF = AS_OF or str(tot["last_dos"])
display(pd.DataFrame([{**tot, "as_of": AS_OF}]))  # noqa: F821
IN_FORCE = (f"(in_force_from IS NULL OR in_force_from <= DATE'{AS_OF}') "
            f"AND (in_force_to IS NULL OR in_force_to >= DATE'{AS_OF}')")

# COMMAND ----------

# MAGIC %md ## 2 · Knowledge base build: records by status, and approved records by how they were read
# MAGIC A record is one statement in one edition: the same rule in five editions is five records. Section 3 merges them.

# COMMAND ----------

display(spark.sql(f"""
    SELECT status, count(*) AS records FROM {T('records_current')} WHERE record_id = part_of
    GROUP BY status ORDER BY records DESC"""))  # noqa: F821
display(spark.sql(f"""
    SELECT origin, execution_class, count(*) AS approved_records FROM {T('records_current')}
    WHERE record_id = part_of AND status = 'approved' GROUP BY origin, execution_class
    ORDER BY origin, execution_class"""))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 3 · Rules: approved rules, editions merged (policy_rules: one rule per continuous period)
# MAGIC Level: Violation (checkable in full on a claim), Lead (a person checks a condition first), Reference only
# MAGIC (documentation, qualification, authorization: lookup only). Codes: codes the rules are written about.

# COMMAND ----------

spark.sql(f"""
    CREATE OR REPLACE TEMP VIEW p01_rules AS
    SELECT p.code, p.level, p.source, p.rule_key, p.in_force_from, p.in_force_to, coalesce(o.origin, 'unknown') AS origin
    FROM {BI('policy_rules')} p
    LEFT JOIN (SELECT rr.rule_key, max(rc.origin) AS origin
               FROM {T('rule_records')} rr JOIN {T('records_current')} rc ON rc.part_of = rr.record_id
               GROUP BY rr.rule_key) o ON o.rule_key = p.rule_key""")  # noqa: F821
print(f"In force on {AS_OF}, and ever approved (any date):")
display(spark.sql(f"""
    SELECT coalesce(level, 'All levels') AS level,
           count(DISTINCT CASE WHEN {IN_FORCE} THEN rule_key END) AS rules_in_force,
           count(DISTINCT CASE WHEN {IN_FORCE} THEN code END) AS codes_in_force,
           count(DISTINCT rule_key) AS rules_any_date, count(DISTINCT code) AS codes_any_date
    FROM p01_rules GROUP BY GROUPING SETS ((level), ()) ORDER BY level"""))  # noqa: F821
by_source = spark.sql(f"""
    SELECT source, level, count(DISTINCT rule_key) AS rules FROM p01_rules WHERE {IN_FORCE}
    GROUP BY source, level""").toPandas()  # noqa: F821
if len(by_source):
    display(by_source.pivot_table(index="source", columns="level", values="rules", aggfunc="sum", fill_value=0,  # noqa: F821
                                  margins=True, margins_name="All").reset_index())
display(spark.sql(f"""
    SELECT CASE origin WHEN 'table' THEN 'AHCCCS table, read by code'
                       WHEN 'model' THEN 'Manual or guide, proposed by AI'
                       WHEN 'pattern' THEN 'Manual or guide, found by a text pattern'
                       WHEN 'pattern+model' THEN 'Manual or guide, AI and a text pattern agree'
                       WHEN 'sme' THEN 'Written by a reviewer (a correction)' ELSE origin END AS how_read,
           level, count(DISTINCT rule_key) AS rules_in_force
    FROM p01_rules WHERE {IN_FORCE} GROUP BY 1, 2 ORDER BY 1, 2"""))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 4 · Approved rules that run in claim checks (as d02 selects them), and why the others do not

# COMMAND ----------

open_conflicts = {x for cf in store.read("conflicts") if cf.get("build_id") == build_id
                  and not str(cf.get("status") or "").startswith("resolved") for x in (cf["record_a"], cf["record_b"])}
rules, skipped = DT.prepare(current, open_conflicts=open_conflicts, ffs_known=True)
display(pd.DataFrame(DT.coverage(rules, skipped)))  # noqa: F821
key_of = {r["record_id"]: r["rule_key"] for r in store.read("rule_records")}


def _in_force(r):
    return (r.get("start") or "") <= AS_OF and (not r.get("end") or r["end"] >= AS_OF)


run_keys = {key_of.get(r["part_of"]) for r in rules} - {None}
run_keys_now = {key_of.get(r["part_of"]) for r in rules if _in_force(r)} - {None}
print(f"Records that run: {len({r['part_of'] for r in rules}):,}; approved checkable records that do not run: "
      f"{len({x['part_of'] for x in skipped}):,}")
print(f"Rules (policy_rules periods) that run: {len(run_keys):,}; of them in force on {AS_OF}: {len(run_keys_now):,}")
# the codes each running rule is written about, its partners (pairs) and parents (included in), with its window
run_codes = {(str(cd).upper(), r.get("start"), r.get("end")) for r in rules
             for cd in [r.get("code")] + list(r.get("partners") or []) + list(r.get("parents") or []) if cd}
spark.createDataFrame(list(run_codes), "code string, start_d string, end_d string") \
    .createOrReplaceTempView("p01_run_rules")  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 5 · Coverage: paid dollars on codes with an approved rule in force on the service date
# MAGIC Behavioral health here means a code listed on the B2 matrix (any edition held). A partly covered code counts
# MAGIC its covered days only. "Runs": a rule claim checks run today (section 4) names the code, as its subject, a
# MAGIC partner (pairs) or a parent (included in).

# COMMAND ----------

spark.sql(f"""
    CREATE OR REPLACE TEMP VIEW p01_b2 AS
    SELECT upper(trim(get_json_object(data, '$.code'))) AS code, max(get_json_object(data, '$.description')) AS service
    FROM {T('table_rows')} WHERE source_id = '{B2_SOURCE}' AND get_json_object(data, '$.code') IS NOT NULL
    GROUP BY 1""")  # noqa: F821
spark.sql("""
    CREATE OR REPLACE TEMP VIEW p01_cov AS
    WITH a AS (
      SELECT d.code, d.dos, 1 AS any_rule, max(CASE WHEN r.level IN ('Violation', 'Lead') THEN 1 ELSE 0 END) AS chk
      FROM p01_days d JOIN p01_rules r ON r.code = d.code
        AND (r.in_force_from IS NULL OR d.dos >= r.in_force_from) AND (r.in_force_to IS NULL OR d.dos <= r.in_force_to)
      GROUP BY d.code, d.dos),
    x AS (
      SELECT d.code, d.dos, 1 AS runs
      FROM p01_days d JOIN p01_run_rules r ON r.code = d.code
        AND (r.start_d IS NULL OR d.dos >= to_date(r.start_d)) AND (r.end_d IS NULL OR d.dos <= to_date(r.end_d))
      GROUP BY d.code, d.dos)
    SELECT d.code, d.dos, d.lines, d.paid, b.code IS NOT NULL AS bh, coalesce(a.any_rule, 0) = 1 AS any_rule,
           coalesce(a.chk, 0) = 1 AS checkable_rule, coalesce(x.runs, 0) = 1 AS rule_runs
    FROM p01_days d LEFT JOIN a ON a.code = d.code AND a.dos = d.dos LEFT JOIN x ON x.code = d.code AND x.dos = d.dos
    LEFT JOIN p01_b2 b ON b.code = d.code""")  # noqa: F821
display(spark.sql("""
    SELECT scope, sum(lines) AS lines, round(sum(paid), 0) AS paid, count(DISTINCT code) AS codes,
           count(DISTINCT CASE WHEN any_rule THEN code END) AS codes_with_a_rule,
           round(sum(CASE WHEN any_rule THEN paid END) / sum(paid), 4) AS share_paid_any_rule,
           round(sum(CASE WHEN checkable_rule THEN paid END) / sum(paid), 4) AS share_paid_checkable_rule,
           round(sum(CASE WHEN rule_runs THEN paid END) / sum(paid), 4) AS share_paid_rule_that_runs,
           round(sum(CASE WHEN any_rule THEN lines END) / sum(lines), 4) AS share_lines_any_rule
    FROM (SELECT '1 All professional FFS lines' AS scope, * FROM p01_cov
          UNION ALL SELECT '2 Codes on the B2 matrix (behavioral health)' AS scope, * FROM p01_cov WHERE bh)
    GROUP BY scope ORDER BY scope"""))  # noqa: F821
print(f"Behavioral health codes paid most on days with no approved rule in force (top {TOP}):")
display(spark.sql(f"""
    SELECT c.code, b.service, sum(c.lines) AS lines, round(sum(c.paid), 0) AS paid
    FROM p01_cov c JOIN p01_b2 b ON b.code = c.code WHERE NOT c.any_rule
    GROUP BY c.code, b.service ORDER BY paid DESC LIMIT {TOP}"""))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 6 · Review outcomes
# MAGIC First table: every decision logged, by reviewer and month. Second: each proposed record's latest decision,
# MAGIC by reviewer; right_as_written = approve / (approve + fix + reject), defer left out. Third: table readings.

# COMMAND ----------

display(spark.sql(f"""
    SELECT reviewer, substr(decided_at, 1, 7) AS month, subject_type, decision, count(*) AS decisions
    FROM {T('review_log')} GROUP BY reviewer, substr(decided_at, 1, 7), subject_type, decision
    ORDER BY month, reviewer, subject_type, decision"""))  # noqa: F821
display(spark.sql(f"""
    WITH d AS (SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY subject_type, record_id
                                                         ORDER BY decided_at DESC) AS k
                              FROM {T('review_log')}) WHERE k = 1 AND subject_type = 'record'),
         r AS (SELECT record_id, max(origin) AS origin FROM {T('records')} GROUP BY record_id)
    SELECT coalesce(d.reviewer, 'All reviewers') AS reviewer, count(*) AS records_decided,
           count_if(d.decision = 'approve') AS approve, count_if(d.decision = 'fix') AS fix,
           count_if(d.decision = 'reject') AS reject, count_if(d.decision = 'defer') AS defer,
           round(count_if(d.decision = 'approve') / nullif(count_if(d.decision IN ('approve', 'fix', 'reject')), 0), 3)
             AS right_as_written
    FROM d JOIN r ON r.record_id = d.record_id WHERE r.origin IN ('model', 'pattern', 'pattern+model')
    GROUP BY GROUPING SETS ((d.reviewer), ()) ORDER BY reviewer"""))  # noqa: F821
display(spark.sql(f"""
    SELECT spec, status, reviewer, count(*) AS readings FROM {T('readings')}
    GROUP BY spec, status, reviewer ORDER BY spec, status"""))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 7 · Where sources differ: conflicts in the latest build

# COMMAND ----------

display(spark.sql(f"""
    SELECT split(coalesce(status, ''), ':')[0] AS status, count(*) AS conflicts FROM {T('conflicts')}
    WHERE build_id = '{build_id}' GROUP BY 1"""))  # noqa: F821
display(spark.sql(f"""
    WITH rc AS (SELECT part_of, max(statement) AS statement, max(source_id) AS source_id
                FROM {T('records_current')} GROUP BY part_of)
    SELECT c.relationship, c.codes, a.source_id AS source_a, a.statement AS says_a, b.source_id AS source_b,
           b.statement AS says_b, c.detail
    FROM {T('conflicts')} c LEFT JOIN rc a ON a.part_of = c.record_a LEFT JOIN rc b ON b.part_of = c.record_b
    WHERE c.build_id = '{build_id}' AND NOT coalesce(c.status, '') LIKE 'resolved%'
    ORDER BY c.relationship, c.codes"""))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 8 · Policy update review: rules added, removed or changed between editions (latest build)

# COMMAND ----------

display(spark.sql(f"""
    SELECT d.source_id, v1.version_date AS from_edition, v2.version_date AS to_edition, d.change, count(*) AS rules
    FROM {T('record_diffs')} d
    LEFT JOIN {T('source_versions')} v1 ON v1.source_version_id = d.from_version
    LEFT JOIN {T('source_versions')} v2 ON v2.source_version_id = d.to_version
    WHERE d.build_id = '{build_id}' GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4"""))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 9 · Editions held, by source

# COMMAND ----------

display(spark.sql(f"""
    SELECT v.source_id, max(r.title) AS source, count(*) AS editions, min(v.version_date) AS first_edition,
           max(v.version_date) AS last_edition
    FROM {T('source_versions')} v
    LEFT JOIN {T('source_registry')} r ON r.source_id = v.source_id
      AND coalesce(r.document_key, 'main') = coalesce(v.document_key, 'main')
    WHERE v.status = 'active' GROUP BY v.source_id ORDER BY v.source_id"""))  # noqa: F821

# COMMAND ----------

# MAGIC %md ## 10 · Latest detection run, grouped as on the deck; and one example flag (no ids)
# MAGIC A line flagged by two checks counts once in each group and once in "All flagged lines"; at_risk takes each
# MAGIC line's largest issue. The example is a same-day pair violation from the latest run.

# COMMAND ----------

display(spark.sql(f"""
    SELECT run_id, run_at, pie_version, lines_read, lines_with_pa_number, lines_flagged, violation_lines, lead_lines,
           round(paid_on_flagged_lines, 0) AS paid_on_flagged_lines
    FROM {T('detect_runs')} WHERE run_id = '{run_id}'"""))  # noqa: F821
display(spark.sql(f"""
    WITH f AS (
      SELECT line_id, tier, paid, at_risk,
             CASE WHEN check_type IN ('pair_prohibited', 'included_in') THEN '1 Same-day code pairs'
                  WHEN check_type IN ('units_limit', 'frequency_limit', 'units_limit_authorized',
                                      'frequency_limit_authorized') THEN '2 Daily unit and service limits'
                  WHEN substr(check_type, 1, 3) = 'pa_' THEN '3 Prior authorization'
                  WHEN check_type = 'telehealth_pos_code' THEN '4 Telehealth place of service 02, 10 or 99'
                  WHEN check_type LIKE 'telehealth%' THEN '5 Telehealth site or modifier'
                  ELSE concat('6 Other: ', check_type) END AS grp
      FROM {T('findings')} WHERE run_id = '{run_id}'),
    g AS (SELECT grp, line_id, max(tier) AS tier, first(paid) AS paid, max(at_risk) AS at_risk FROM f
          GROUP BY grp, line_id
          UNION ALL
          SELECT '7 All flagged lines' AS grp, line_id, max(tier) AS tier, first(paid) AS paid, max(at_risk) AS at_risk
          FROM f GROUP BY line_id)
    SELECT grp AS check_group, count(*) AS lines, count_if(tier = 'violation') AS violation_lines,
           count_if(tier = 'lead') AS lead_lines, round(sum(paid), 0) AS paid_on_lines,
           round(sum(at_risk), 0) AS at_risk,
           round(sum(CASE WHEN tier = 'violation' THEN at_risk END), 0) AS at_risk_violation_lines,
           round(sum(CASE WHEN tier = 'lead' THEN at_risk END), 0) AS at_risk_lead_lines
    FROM g GROUP BY grp ORDER BY grp"""))  # noqa: F821
display(spark.sql(f"""
    SELECT dos AS service_date, code, units, round(paid_units, 2) AS paid_units, round(paid, 2) AS paid,
           round(at_risk, 2) AS at_risk, evidence, statement AS rule, source, version AS edition, locator AS where_in_source,
           quote AS policy_words
    FROM {T('findings')}
    WHERE run_id = '{run_id}' AND check_type = 'pair_prohibited' AND tier = 'violation' AND at_risk > 0
    ORDER BY dos DESC, at_risk DESC LIMIT 3"""))  # noqa: F821
