# a02 extra cells for 7.1.13 (12/08/2026). Paste each block as a new cell in a02_authorization_checks, after 3d.
# Tested on local Spark with a synthetic world (smoke_a02_cells.py): 3e 0 differ; 4b lists the estimated units-over line; 4c runs.

# COMMAND ----------

# 3e · Independent recheck of every pair with a finding (units over, dates outside, code not approved) and of
# SAMPLE_PAIRS pairs with a line billed over and paid within: the lines section 3's random pairs rarely reach
spark.sql(f"""
    CREATE OR REPLACE TEMP VIEW a02_pairs AS
    SELECT DISTINCT m, p FROM (
      SELECT coalesce({s(c['member'])}, '') AS m, coalesce({s(c['provider'])}, '') AS p
      FROM {PA_TABLE}
      WHERE {s(c['pa'])} IN (SELECT pa FROM a02_status
                             WHERE pa_status IN ('pa_units_over', 'pa_dates_outside', 'pa_code_not_approved'))
      UNION ALL
      SELECT m, p FROM (
        SELECT m, p FROM (
          SELECT DISTINCT coalesce({s(c['member'])}, '') AS m, coalesce({s(c['provider'])}, '') AS p
          FROM {PA_TABLE}
          WHERE {s(c['pa'])} IN (SELECT pa FROM a02_status WHERE pa_status = 'pa_within_billed_over'))
        ORDER BY sha2(concat_ws('|', m, p, '{SEED}'), 256) LIMIT {int(SAMPLE_PAIRS)}))""")  # noqa: F821
spark.sql(f"""
    CREATE OR REPLACE TEMP VIEW a02_numbers AS
    SELECT DISTINCT {s(c['pa'])} AS pa FROM {PA_TABLE} t
    JOIN a02_pairs x ON x.m = coalesce({s('t.' + c['member'])}, '') AND x.p = coalesce({s('t.' + c['provider'])}, '')
    """)  # noqa: F821
pa_rows = [{k: r[k] for k in ("pa", "line", "code", "units", "status", "from", "to", "member", "provider", "price")}
           for r in (x.asDict() for x in spark.sql(f"""
    SELECT {s(c['pa'])} AS pa, {s(c['line'])} AS line, {s(c['code'])} AS code, {c['units']} AS units,
           {s(c['status'])} AS status, try_cast({c['from']} AS DATE) AS `from`, try_cast({c['to']} AS DATE) AS `to`,
           {s(c['member'])} AS member, {s(c['provider'])} AS provider,
           {f"try_cast({c['price']} AS DOUBLE)" if c['price'] else "CAST(NULL AS DOUBLE)"} AS price
    FROM {PA_TABLE} WHERE {s(c['pa'])} IN (SELECT pa FROM a02_numbers)""").collect())]  # noqa: F821
where = (f"({run['where_sql']}) AND trim(CAST({PA_NUMBER} AS STRING)) IN (SELECT pa FROM a02_numbers)")
sample_sql = DT.lines_sql(run["claims_table"], where=where, forms=tuple((run["forms"] or "A").split(",")),
                          since=run["since"], until=run["until"], ffs_where=run["ffs_where"],
                          columns={"dos_end": run["end_date_column"], "pa": PA_NUMBER})
spark.sql(f"SELECT line_id, pa, code, mods, dos, dos_end, units, paid FROM ({sample_sql}) WHERE pa IS NOT NULL") \
    .createOrReplaceTempView("a02_lines")  # noqa: F821
lines = [r.asDict() for r in spark.sql(f"""
    SELECT l.*, {", ".join("s." + x for x in DT.PRICE_COLS)}
    FROM a02_lines l JOIN a02_status s USING (line_id)""").collect()]  # noqa: F821
want = AU.oracle(pa_rows, lines)
got = {r["line_id"]: r["pa_status"] for r in spark.sql("SELECT line_id, pa_status FROM a02_status").collect()  # noqa: F821
       if r["line_id"] in want}
diff = [{"line_id": k, "run_status": got.get(k), "recheck_status": v} for k, v in sorted(want.items())
        if got.get(k) != v]
print(f"{len(pa_rows):,} PA rows of {spark.table('a02_numbers').count():,} numbers; {len(lines):,} claim lines "  # noqa: F821
      f"rechecked; {len(want) - len(diff):,} agree, {len(diff):,} differ")
display(pd.Series(want, dtype=object).value_counts().rename_axis("status").rename("lines").reset_index())  # noqa: F821
display(pd.DataFrame(diff[:200]) if diff else pd.DataFrame([{"differences": 0}]))  # noqa: F821

# COMMAND ----------

# 4b · Paid units basis of the lines above and billed over their authorization; the units-over lines whose paid units
# are estimated (no known price explains the payment), with every price the run knew for them
display(spark.sql("""
    SELECT pa_status, paid_units_basis, count(*) AS lines, round(sum(excess), 2) AS units_above,
           round(sum(at_risk), 2) AS at_risk
    FROM a02_status WHERE pa_status IN ('pa_units_over', 'pa_within_billed_over')
    GROUP BY 1, 2 ORDER BY 1, 2"""))  # noqa: F821
display(spark.sql("""
    SELECT code, date_format(dos, 'yyyy-MM') AS month, units AS billed, round(paid, 2) AS paid,
           round(paid_units, 2) AS paid_units, round(pay_rate, 4) AS pay_rate, ep_units AS units_approved,
           ep_price AS pa_price, round(cum_paid / ep_units, 4) AS paid_per_approved_unit,
           round(cum_paid, 2) AS payments_through_line, round(worth, 2) AS worth, round(excess, 2) AS units_above,
           round(at_risk, 2) AS at_risk, round(price_mods, 4) AS price_mods, round(price_pos, 4) AS price_pos,
           round(price_code, 4) AS price_code, round(price_prov, 4) AS price_prov, round(price_est, 4) AS price_est
    FROM a02_status WHERE pa_status = 'pa_units_over' AND paid_units_basis = 'estimated'
    ORDER BY code, dos"""))  # noqa: F821

# COMMAND ----------

# 4c · Units over dated from 10/01/2026, by the authorization's price: lines whose authorization carries a price below
# the fee in force (FFY27 from 10/01; drugs quarterly) stay findings under 7.1.13
display(spark.sql("""
    SELECT code, date_format(dos, 'yyyy-MM') AS month, ep_price AS pa_price, round(pay_rate, 4) AS pay_rate,
           paid_units_basis, count(*) AS lines, round(sum(excess), 2) AS units_above, round(sum(at_risk), 2) AS at_risk
    FROM a02_status WHERE pa_status = 'pa_units_over' AND dos >= DATE'2026-10-01'
    GROUP BY 1, 2, 3, 4, 5 ORDER BY 1, 2, 3"""))  # noqa: F821
