SELECT count(*) AS rows_,
       count(DISTINCT CASE_NO) AS cases,
       count(DISTINCT EVENT_PA_NO) AS events,
       count(DISTINCT concat(ACTVTY_PA_NO, '|', ACTVTY_LN_NO)) AS pa_lines,
       count(DISTINCT CRN) AS crns,
       round(avg(CASE WHEN nullif(trim(CRN), '') IS NULL THEN 0 ELSE 1 END), 4) AS crn_fill,
       round(avg(CASE WHEN nullif(trim(HP_ID), '') IS NULL THEN 0 ELSE 1 END), 4) AS health_plan_fill,
       round(avg(CASE WHEN ACTVTY_UNITS_ALLOW > 0 THEN 1 ELSE 0 END), 4) AS units_allow_fill,
       round(avg(CASE WHEN ACTVTY_TOT_UNITS_ALLOW > 0 THEN 1 ELSE 0 END), 4) AS tot_units_allow_fill,
       min(EVENT_BEG_DAT) AS first_event, max(EVENT_BEG_DAT) AS last_event, max(ODS_LOAD_DATE) AS loaded
FROM main.prod_input.pa_case_event_activity



SELECT CASE_TYP, EVENT_TYP, EVENT_TYP_DESC, EVENT_STA, ACTVTY_STA, PR_TYP,
       count(*) AS rows_, count(DISTINCT EVENT_PA_NO) AS events, count(DISTINCT PR_ID) AS providers
FROM main.prod_input.pa_case_event_activity
GROUP BY 1, 2, 3, 4, 5, 6 ORDER BY rows_ DESC LIMIT 60


SELECT upper(trim(ACTVTY_PROC_CD)) AS code, first(proc_cd_desc) AS description, count(*) AS rows_,
       count(DISTINCT EVENT_PA_NO) AS events, count(DISTINCT PR_ID) AS providers,
       percentile_approx(ACTVTY_UNITS_ALLOW, 0.5) AS median_units_allowed,
       percentile_approx(datediff(EVENT_END_DAT, EVENT_BEG_DAT) + 1, 0.5) AS median_days_authorized
FROM main.prod_input.pa_case_event_activity
WHERE upper(trim(ACTVTY_PROC_CD)) RLIKE '^(H[02][0-9]{3}|S9480|S5150|S5151|T1016|T1019|T2016|T2017)$'
GROUP BY 1 ORDER BY rows_ DESC LIMIT 50




SELECT 'claims ClaimID' AS src, length(trim(CAST(ClaimID AS STRING))) AS len, count(*) AS n,
       min(trim(CAST(ClaimID AS STRING))) AS example
FROM main.prod_input.all_data_C_A WHERE CAST(CLM_TYP AS STRING) = 'F' GROUP BY 1, 2
UNION ALL
SELECT 'pa CRN', length(trim(CRN)), count(*), min(trim(CRN))
FROM main.prod_input.pa_case_event_activity GROUP BY 1, 2
ORDER BY 1, 3 DESC





SELECT column_name, data_type FROM main.information_schema.columns
WHERE table_schema = 'prod_input' AND table_name = 'all_data_c_a'
  AND lower(column_name) RLIKE 'crn|claim|clm|icn|tcn'





WITH pa_code AS (
  SELECT d.code, max(d.pa_code) AS pa_code
  FROM (SELECT from_json(data, 'struct<code:string, pa_code:string>') AS d
        FROM main.policy_kb.kb_table_rows WHERE spec = 'pa_guidelines')
  GROUP BY d.code),
crns AS (SELECT DISTINCT trim(CRN) AS crn FROM main.prod_input.pa_case_event_activity
         WHERE nullif(trim(CRN), '') IS NOT NULL),
nos AS (SELECT DISTINCT trim(EVENT_PA_NO) AS pa_no FROM main.prod_input.pa_case_event_activity),
l AS (
  SELECT trim(CAST(ClaimID AS STRING)) AS claim_id, upper(trim(CAST(PROC_CD AS STRING))) AS code,
         CASE WHEN trim(CAST(EVENT_PA_NO AS STRING)) IN ('', '-1') OR trim(CAST(EVENT_PA_NO AS STRING)) RLIKE '^0+$'
              THEN NULL ELSE trim(CAST(EVENT_PA_NO AS STRING)) END AS pa_no
  FROM main.prod_input.all_data_C_A
  WHERE CAST(CLM_TYP AS STRING) = 'F' AND CAST(FORM_TYP AS STRING) = 'A'
    AND to_date(Svc_Begin_Dt) >= DATE'2025-01-01' AND CAST(PMT_AMT AS DOUBLE) > 0)
SELECT coalesce(p.pa_code, 'not in PA file') AS pa_file_says, l.pa_no IS NOT NULL AS number_on_line, count(*) AS lines,
       round(avg(CASE WHEN c.crn IS NOT NULL THEN 1 ELSE 0 END), 4) AS share_claim_in_pa_table,
       round(avg(CASE WHEN n.pa_no IS NOT NULL THEN 1 ELSE 0 END), 4) AS share_number_in_pa_table
FROM l
LEFT JOIN pa_code p ON p.code = l.code
LEFT JOIN crns c ON c.crn = l.claim_id
LEFT JOIN nos n ON n.pa_no = l.pa_no
GROUP BY 1, 2 ORDER BY 1, 2





WITH pa_line AS (
  SELECT trim(ACTVTY_PA_NO) AS pa_no, trim(ACTVTY_LN_NO) AS ln, upper(trim(ACTVTY_PROC_CD)) AS code,
         max(ACTVTY_UNITS_ALLOW) AS units_allowed, min(EVENT_BEG_DAT) AS auth_from, max(EVENT_END_DAT) AS auth_to,
         max(ACTVTY_STA) AS status, max(trim(PR_ID)) AS pr_id
  FROM main.prod_input.pa_case_event_activity GROUP BY 1, 2, 3),
auth AS (
  SELECT pa_no, code, sum(units_allowed) AS units_allowed, min(auth_from) AS auth_from, max(auth_to) AS auth_to,
         collect_set(status) AS statuses, collect_set(pr_id) AS pa_providers
  FROM pa_line GROUP BY 1, 2),
billed AS (
  SELECT trim(CAST(EVENT_PA_NO AS STRING)) AS pa_no, upper(trim(CAST(PROC_CD AS STRING))) AS code,
         sum(CAST(QUANTITY_PAID AS DOUBLE)) AS units_paid, sum(CAST(PMT_AMT AS DOUBLE)) AS paid,
         min(to_date(Svc_Begin_Dt)) AS first_dos, max(coalesce(to_date(Svc_End_Dt), to_date(Svc_Begin_Dt))) AS last_dos,
         collect_set(trim(CAST(BProv_ID AS STRING))) AS bprovs, collect_set(trim(CAST(SProv_ID AS STRING))) AS sprovs
  FROM main.prod_input.all_data_C_A
  WHERE CAST(CLM_TYP AS STRING) = 'F' AND CAST(FORM_TYP AS STRING) = 'A'
    AND to_date(Svc_Begin_Dt) >= DATE'2025-01-01' AND trim(CAST(EVENT_PA_NO AS STRING)) RLIKE '[1-9]'
  GROUP BY 1, 2)
SELECT count(*) AS number_code_pairs,
       sum(CASE WHEN a.pa_no IS NULL THEN 1 ELSE 0 END) AS not_in_pa_table,
       sum(CASE WHEN b.units_paid > a.units_allowed THEN 1 ELSE 0 END) AS units_paid_over_allowed,
       round(sum(CASE WHEN b.units_paid > a.units_allowed
                      THEN b.paid * (b.units_paid - a.units_allowed) / b.units_paid ELSE 0 END), 0) AS paid_above_allowed,
       sum(CASE WHEN b.first_dos < a.auth_from OR b.last_dos > a.auth_to THEN 1 ELSE 0 END) AS billed_outside_dates,
       sum(CASE WHEN NOT array_contains(a.statuses, 'A') THEN 1 ELSE 0 END) AS no_line_with_status_a,
       sum(CASE WHEN size(array_intersect(a.pa_providers, array_union(b.bprovs, b.sprovs))) = 0 THEN 1 ELSE 0 END)
         AS pa_for_another_provider
FROM billed b LEFT JOIN auth a ON a.pa_no = b.pa_no AND a.code = b.code




SELECT count(*) AS lines,
       round(avg(CASE WHEN nullif(trim(CAST(date_of_birth AS STRING)), '') IS NULL THEN 1 ELSE 0 END), 4) AS share_no_dob,
       sum(CASE WHEN to_date(date_of_birth) > to_date(Svc_Begin_Dt) THEN 1 ELSE 0 END) AS dob_after_service,
       sum(CASE WHEN floor(months_between(to_date(Svc_Begin_Dt), to_date(date_of_birth)) / 12) > 110 THEN 1 ELSE 0 END) AS age_over_110,
       min(to_date(date_of_birth)) AS earliest_dob, max(to_date(date_of_birth)) AS latest_dob
FROM main.prod_input.all_data_C_A
WHERE CAST(CLM_TYP AS STRING) = 'F' AND CAST(FORM_TYP AS STRING) = 'A' AND to_date(Svc_Begin_Dt) >= DATE'2026-04-01'





WITH pa_lines AS (
  SELECT trim(CAST(MEMBER_KEY AS STRING)) AS member, trim(CAST(BProv_ID AS STRING)) AS bprov,
         CASE WHEN trim(CAST(EVENT_PA_NO AS STRING)) IN ('', '-1') OR trim(CAST(EVENT_PA_NO AS STRING)) RLIKE '^0+$'
              THEN NULL ELSE trim(CAST(EVENT_PA_NO AS STRING)) END AS pa_no
  FROM main.prod_input.all_data_C_A
  WHERE CAST(FORM_TYP AS STRING) = 'A' AND to_date(Svc_Begin_Dt) >= DATE'2024-10-01' AND CAST(PMT_AMT AS DOUBLE) > 0)
SELECT count(*) AS pa_numbers,
       sum(CASE WHEN members > 1 THEN 1 ELSE 0 END) AS on_2plus_members,
       sum(CASE WHEN bprovs > 1 THEN 1 ELSE 0 END) AS on_2plus_billing_providers
FROM (SELECT pa_no, count(DISTINCT member) AS members, count(DISTINCT bprov) AS bprovs
      FROM pa_lines WHERE pa_no IS NOT NULL GROUP BY pa_no)



WITH pa_lines AS (
  SELECT upper(trim(CAST(PROC_CD AS STRING))) AS code, coalesce(CAST(CLM_TYP AS STRING), '(blank)') AS clm_typ,
         trim(CAST(MEMBER_KEY AS STRING)) AS member, trim(CAST(BProv_ID AS STRING)) AS bprov,
         CASE WHEN trim(CAST(EVENT_PA_NO AS STRING)) IN ('', '-1') OR trim(CAST(EVENT_PA_NO AS STRING)) RLIKE '^0+$'
              THEN NULL ELSE trim(CAST(EVENT_PA_NO AS STRING)) END AS pa_no,
         CAST(QUANTITY_PAID AS DOUBLE) AS units, CAST(PMT_AMT AS DOUBLE) AS paid
  FROM main.prod_input.all_data_C_A
  WHERE CAST(FORM_TYP AS STRING) = 'A' AND to_date(Svc_Begin_Dt) >= DATE'2024-10-01' AND CAST(PMT_AMT AS DOUBLE) > 0)
SELECT pa_no, clm_typs, members, billing_providers, codes, lines, units, paid
FROM (SELECT pa_no, array_join(array_sort(collect_set(clm_typ)), ' ') AS clm_typs,
             count(DISTINCT member) AS members, count(DISTINCT bprov) AS billing_providers,
             count(DISTINCT code) AS codes, count(*) AS lines, sum(units) AS units, round(sum(paid), 0) AS paid
      FROM pa_lines WHERE pa_no IS NOT NULL GROUP BY pa_no)
WHERE members > 1 OR billing_providers > 1
ORDER BY members DESC, billing_providers DESC, paid DESC LIMIT 50
      




  


