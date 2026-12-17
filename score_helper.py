"""
Feature engineering pipeline.

Artifact contract (what the merged .pkl must contain after training):
  Encoders   : main_encoder, visit_count_encoder, line_item_encoder
  Freq/PMI   : diag_pair_freq_map, diag_pair_pmi_table,
               proc_mod_pair_freq_map, proc_mod_pair_pmi_table
  Scaler     : scaler
  Thresholds : thresholds  (keys vary by perspective)
  Filters    : filtered_cols, survived_diag_proc_cols, survived_proc_mod_cols
  Features   : expected_features
  Models     : iso_forest, autoencoder, ocsvm, kmeans, ae_architecture
  Provider   : provider_reference (peer baselines), provider_kept_levels, provider_code_reference,
               provider_upstream_features, provider_raw_values,
               diag_pair_provider_count_map, proc_mod_pair_provider_count_map,
               diag_pair_rare_freq, proc_mod_pair_rare_freq

Usage:
  # Training (provider)
  provider_features, artifacts = create_provider_features_df(
      train_df, hotencoding_columns, DATA_ROOT, provider_id, mode='train')
  provider_features = create_procedure_code_features(train_df, provider_features, provider_id)
  provider_features_scaled, scaler = scale_features(
      provider_features, provider_id, mode='train', already_scaled=True)
  artifacts['scaler'] = scaler
  full_artifacts = {**artifacts, **model_bundle}
  save_artifacts(full_artifacts, ARTIFACT_PATH)

  # Scoring (provider): unchanged
  artifacts = load_artifacts(ARTIFACT_PATH)
  provider_features = create_provider_features_df(
      scoring_df, hotencoding_columns, DATA_ROOT, provider_id,
      mode='score', artifacts=artifacts)
  provider_features = create_procedure_code_features(scoring_df, provider_features, provider_id)
  provider_features_scaled, _ = scale_features(
      provider_features, provider_id, mode='score', scaler=artifacts['scaler'])

Provider perspective, Dec 2026 revision: see the note above create_provider_features_df.
The patient, visit and claim functions are unchanged. compute_pmi now splits pairs on '__';
perspectives that use use_pmi=True pick this up the next time they are trained (saved PMI tables are untouched).
"""

from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd
import numpy as np
import joblib
import json
import gc


# ============================================================================
# CONSTANTS
# ============================================================================

DIAGNOSTIC_HIERARCHY_PREFIXES = [
    'num_unique_diag4_codes',
    'num_unique_diag3_codes',
    'diagnosis_diversity_ratio_level_III',
    'diagnosis_diversity_ratio_level_II',
    'diagnosis_diversity_ratio_level_I',
    'diagnosis_diversity_ratio_avg',
    'diag_1_level_I', 'diag_1_level_II', 'diag_1_level_III',
    'diag_2_level_I', 'diag_2_level_II', 'diag_2_level_III',
    'diag_3_level_I', 'diag_3_level_II', 'diag_3_level_III',
    'diag_4_level_I', 'diag_4_level_II', 'diag_4_level_III',
]

KEEP_NAN_FEATURES = ['POS_DESC_nan', 'PROC_CD_nan']

DIAG_PROC_PREFIX = 'diag_cd_1_proc_cd_pair'
PROC_MOD_PREFIX  = 'procmodif_proc_pair'

# Pair columns handled via frequency+PMI encoding in provider perspective.
# Automatically stripped from hotencoding_columns before OHE.
PROVIDER_PAIR_COLUMNS = ['diag_cd_1_proc_cd_pair', 'procmodif_proc_pair']

# Separator between the two codes of a pair column (set in create_a_modeling_file)
PAIR_SEPARATOR = '__'


# THRESHOLD FUNCTIONS


def get_provider_threshold(df):
    n = df.shape[0]
    base = max(int(0.04 * n), 5)
    return (
        int(base * 2.5) / n,
        int(base * 3.5) / n,
        int(base * 2.5) / n,
    )

def get_visit_claim_threshold(df):
    n = df.shape[0]
    rare  = max(int(0.002 * n), 100)
    glob  = max(int(0.004 * n), 200)
    return rare / n, glob / n

def get_patient_threshold(df):
    n = df.shape[0]
    rare  = max(int(0.008 * n), 50)
    glob  = max(int(0.01 * n), 100)
    return rare / n, glob / n

get_threshold = get_visit_claim_threshold


# SHARED UTILITIES

def _validate_mode(mode, artifacts):
    """
    FIX: was called in visit/claim/patient functions but never defined.
    Raises ValueError for invalid mode. In score mode, warns if key
    artifacts are missing so the caller gets a clear error early.
    """
    valid = {'train', 'score', 'legacy'}
    if mode not in valid:
        raise ValueError(f"mode must be one of {valid}, got '{mode}'")
    if mode == 'score' and not artifacts:
        raise ValueError(
            "artifacts dict is empty in score mode. "
            "Load artifacts from the saved .pkl before calling feature functions."
        )


def _encode_categorical(df, columns, encoder=None):
    if encoder is None:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoded = encoder.fit_transform(df[columns])
    else:
        encoded = encoder.transform(df[columns])
    encoded_df = pd.DataFrame(
        encoded, columns=encoder.get_feature_names_out(columns), index=df.index)
    return encoder, encoded_df

def _remove_nan_columns(df):
    drop = [c for c in df.columns if c.endswith('_nan') and c not in KEEP_NAN_FEATURES]
    return df.drop(columns=drop, errors='ignore')

def _drop_diagnostic_hierarchy(df):
    drop = [c for c in df.columns for pfx in DIAGNOSTIC_HIERARCHY_PREFIXES if c.startswith(pfx)]
    return df.drop(columns=drop, errors='ignore')

def _bucket_rare_pairs(df, pair_prefix, threshold, survived_cols=None):
    pair_cols = [c for c in df.columns if c.startswith(pair_prefix)]
    pair_type = 'diag_proc' if 'diag' in pair_prefix else 'proc_mod'
    if not pair_cols:
        return df, survived_cols or []
    if survived_cols is None:
        usage = (df[pair_cols] != 0).sum(axis=0) / max(len(df), 1)
        survived_cols = usage[usage >= threshold].index.tolist()
    rare_cols = [c for c in pair_cols if c not in survived_cols]
    if rare_cols:
        rare_vals = df[rare_cols]
        total = rare_vals.sum(axis=1).replace(0, np.nan)
        shares = rare_vals.div(total, axis=0).fillna(0)
        df[f'rare_{pair_type}_present'] = (total.fillna(0) > 0).astype(int)
        df[f'rare_{pair_type}_count']   = (rare_vals > 0).sum(axis=1)
        df[f'rare_{pair_type}_volume']  = total.fillna(0)
        df[f'rare_{pair_type}_max']     = rare_vals.max(axis=1)
        df[f'rare_{pair_type}_hhi']     = (shares ** 2).sum(axis=1).fillna(0)
        df.drop(columns=rare_cols, inplace=True)
    else:
        for suffix in ('present', 'count', 'volume', 'max', 'hhi'):
            df[f'rare_{pair_type}_{suffix}'] = 0
    return df, survived_cols

def _frequency_filter(df, retain_prefixes, threshold, filtered_cols=None):
    retain = [c for c in df.columns if any(c.startswith(p) for p in retain_prefixes)]
    candidates = [c for c in df.columns if c not in retain]
    if filtered_cols is None:
        usage = (df[candidates] != 0).sum(axis=0) / max(len(df), 1)
        filtered_cols = usage[usage >= threshold].index.tolist()
    present_filtered = [c for c in filtered_cols if c in df.columns]
    final = retain + present_filtered
    df = df[[c for c in final if c in df.columns]].fillna(0)
    return df, filtered_cols

def _align_to_expected(df, expected_features, entity_key):
    current = set(df.columns)
    expected = set(expected_features)
    missing = expected - current
    if missing:
        missing_df = pd.DataFrame(0, index=df.index, columns=list(missing))
        df = pd.concat([df, missing_df], axis=1)
    df = df[expected_features].fillna(0)
    return df

def _safe_divide(numerator, denominator):
    """Division with zero/null protection: returns Series with 0 for bad denominators."""
    return (numerator / denominator.replace(0, np.nan)).fillna(0)


# PMI COMPUTATION

def compute_pmi(raw_df, pair_col, component_cols, min_count=5):
    n = len(raw_df)
    col_a, col_b = component_cols
    pair_counts = raw_df[pair_col].value_counts()
    pair_counts = pair_counts[pair_counts >= min_count]
    a_counts = raw_df[col_a].astype(str).value_counts() / n
    b_counts = raw_df[col_b].astype(str).value_counts() / n
    records = []
    for pair, count in pair_counts.items():
        p_pair = count / n
        # Pairs are built as CODE_A + '__' + CODE_B. Splitting on the first single underscore left the
        # second code as '_90837', which was never found, so every PMI came out near +30.
        sep = PAIR_SEPARATOR if PAIR_SEPARATOR in str(pair) else '_'
        parts = str(pair).split(sep, 1) if sep in str(pair) else [str(pair), '']
        a_val, b_val = parts[0], parts[1] if len(parts) > 1 else ''
        p_a = a_counts.get(a_val, 1e-10)
        p_b = b_counts.get(b_val, 1e-10)
        pmi = np.log2(p_pair / (p_a * p_b)) if (p_a * p_b) > 0 else 0
        records.append({pair_col: pair, 'pmi': pmi, 'count': count})
    return pd.DataFrame(records)


def filter_pairs_by_pmi(raw_df, pair_col, component_cols,
                        pmi_threshold=0.5, min_count=5, pmi_table=None):
    if pmi_table is None:
        pmi_table = compute_pmi(raw_df, pair_col, component_cols, min_count)
    passing = set(pmi_table.loc[pmi_table['pmi'] >= pmi_threshold, pair_col])
    raw_df = raw_df.copy()
    raw_df[pair_col] = raw_df[pair_col].where(
        raw_df[pair_col].isin(passing), other='__low_pmi__')
    return raw_df, pmi_table, passing


# SCALING HELPER

def scale_features(df, entity_key, mode='train', scaler=None, already_scaled=False):
    """
    Scale feature matrix.

    Returns (scaled_array, scaler).
    Caller is responsible for storing scaler in artifacts:
        provider_features_scaled, scaler = scale_features(df, key, mode='train')
        artifacts['scaler'] = scaler

    already_scaled=True (train mode, provider perspective): the features are already distances from the
    peer baseline, so the scaler that is returned leaves them as they are (mean 0, scale 1). It is a normal
    StandardScaler, so the unchanged scoring call (mode='score', scaler=artifacts['scaler']) keeps working.
    """
    feature_cols = [c for c in df.columns if c != entity_key]
    if mode == 'train':
        scaler = StandardScaler()
        scaler.fit(df[feature_cols])
        if already_scaled:
            scaler.mean_ = np.zeros_like(scaler.mean_)
            scaler.var_ = np.ones_like(scaler.var_)
            scaler.scale_ = np.ones_like(scaler.scale_)
        scaled = scaler.transform(df[feature_cols])
    else:
        if scaler is None:
            raise ValueError("scaler must be provided in score mode.")
        scaled = scaler.transform(df[feature_cols])
    return scaled, scaler


# ARTIFACT I/O

def save_artifacts(artifacts, path):
    joblib.dump(artifacts, path)

def load_artifacts(path):
    return joblib.load(path)


# PROVIDER PERSPECTIVE
#
# One row per provider, every column already comparable across providers:
#   1. rates and shares, not counts, so a short scoring window reads like the longer training window;
#   2. each value is placed against the provider's peer group (median and spread of training providers
#      with at least MIN_REFERENCE_LINES lines; see _fit_provider_reference for small peer groups);
#   3. the distance from the peer baseline is capped at Z_CAP, then discounted for the number of lines behind it
#      (see _size_weight): a rate measured on few lines is noisier, so the same distance is weaker evidence.
# Size itself (lines, lines per month) is not a feature: it is saved with the provider values for review.
# The baselines are fitted once, in training, and reused at scoring.

PEER_GROUPS = {
    '85': 'therapist', '86': 'therapist', '87': 'therapist',
    'A4': 'substance use counselor',
    '11': 'psychologist',
    '08': 'prescriber', '31': 'prescriber', '19': 'prescriber', 'CN': 'prescriber',
    'BC': 'behavior analyst',
    'A6': 'agency',
}
ALL_PROVIDERS = 'all providers'

# Hot-encoded columns that describe the patients, not the billing. Their shares are saved with the
# provider values for context and are not model inputs.
PROVIDER_CONTEXT_ROOTS = ['GENDER', 'METRO_RURAL', 'RESERVATION_IND', 'patient_age_group_medicaid']

MIN_REFERENCE_LINES = 30   # lines a provider needs in the training window to count toward a peer baseline
MIN_PEERS = 50             # providers a peer group needs for a baseline of its own (median and spread)
MIN_PEERS_CENTER = 5       # with fewer than MIN_PEERS but at least this many: own median, spread of all providers
SHRINK_LINES = 30          # lines at which a provider's own sampling noise is taken to equal the peer spread
LOG_SPREAD_FLOOR = 0.15    # smallest peer spread for a log-scale measure (1.57 times the peer median = 3)
Z_CAP = 6.0                # largest distance from the baseline a single feature can show
Z_CAP_MIX = 3.0            # same, for the category-mix features (place of service, procedure category, ...):
                           # an unusual mix alone should not outweigh an unusual billing intensity
MIN_LEVEL_MEAN_SHARE = 0.03   # a category level is its own feature when it holds this share of a baseline provider's
MIN_LEVEL_GROUP_SHARE = 0.10  # lines on average, or this share within one peer group; other levels are summed
MIN_LEVEL_GROUP_PEERS = 20    # baseline providers a peer group needs for that second rule
LEVEL_SPREAD_FLOOR = 0.05  # smallest peer spread used for a level share (a share 15 points off the median = 3)
RATIO_LIMIT = 10.0         # a line's units or paid amount counts as at most this many times (or 1/this) the usual
MIN_CODE_LINES = 20        # training lines a procedure code needs for a "usual units / usual paid" reference
UPSTREAM_OUTLIER_Z = 2.99  # same threshold as analyze_patterns_for_overuse

# Positive, right-skewed measures: compared on a log scale.
PROVIDER_LOG_FEATURES = {
    'avg_qty_per_claim_line', 'avg_qty_per_service_day', 'avg_qty_per_patient_month',
    'avg_paid_per_claim_line', 'avg_paid_per_patient_month',
    'units_vs_usual_for_code', 'paid_vs_usual_for_code',
    'visits_per_patient_month', 'avg_lines_per_visit',
    'average_weekly_provider_visit_count', 'average_monthly_provider_visit_count',
    'prov_visit_gap_days_median',
    'diag_pair_freq_mean', 'proc_mod_pair_freq_mean',
}


def _clean_type_code(series):
    code = series.astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
    return code.where(~code.str.fullmatch(r'\d'), '0' + code)


def _as_flag(series):
    """True/False, 'True'/'False' or 1/0 as floats."""
    return pd.to_numeric(series.replace({True: 1, False: 0, 'True': 1, 'False': 0}), errors='coerce')


def _level_shares(shares, root, raw, context, mode, artifacts, baseline, peer_group):
    """
    Category shares for one hot-encoded root. A level keeps its own column when it carries real weight among
    the baseline providers (see MIN_LEVEL_MEAN_SHARE); the other levels are summed into {root}_other_levels.
    "Used at least once by many providers" is not enough: a large provider touches every level.
    """
    if root in PROVIDER_CONTEXT_ROOTS:
        for col in shares.columns:
            context[col] = shares[col]
        return
    kept_levels = artifacts.setdefault('provider_kept_levels', {})
    if mode == 'train':
        pool = shares.loc[baseline] if baseline.any() else shares
        pool_group = peer_group.loc[pool.index]
        keep = pool.mean() >= MIN_LEVEL_MEAN_SHARE
        for name, members in pool.groupby(pool_group):
            if len(members) >= MIN_LEVEL_GROUP_PEERS:
                keep = keep | (members.mean() >= MIN_LEVEL_GROUP_SHARE)
        kept_levels[root] = [c for c in shares.columns if keep[c] and not c.endswith('_nan')]
    kept = [c for c in kept_levels.get(root, []) if c in shares.columns]
    for col in kept:
        raw[col] = shares[col]
    if len(kept) < shares.shape[1] or mode != 'train':
        raw[f'{root}_other_levels'] = (1 - shares[kept].sum(axis=1)).clip(lower=0)


def _provider_pair_features(df, pid, pair_col, component_cols, mode, artifacts,
                            map_key, pmi_key, pmi_threshold, min_count=5):
    """
    Pair statistics per provider, as shares of the provider's lines:
        {type}_freq_mean      average training frequency of the provider's pairs (low = uncommon pairs)
        {type}_pmi_mean       average PMI of the provider's pairs that have one
        {type}_low_pmi_ratio  lines whose pair occurs less often than its two codes would suggest
        {type}_rare_ratio     lines whose pair occurs fewer than min_count times in training
        {type}_solo_ratio     lines whose pair is used by at most one training provider (new pairs included)
        {type}_concentration  HHI of the provider's pair usage (1.0 = one pair only)
    """
    pair_type = 'diag_pair' if 'diag' in pair_col else 'proc_mod_pair'
    count_key, rare_key = f'{pair_type}_provider_count_map', f'{pair_type}_rare_freq'
    if mode == 'train' or artifacts.get(map_key) is None:
        total = len(df)
        artifacts[map_key] = (df[pair_col].value_counts() / total).to_dict()
        artifacts[pmi_key] = compute_pmi(df, pair_col, component_cols, min_count)
        artifacts[count_key] = pid.groupby(df[pair_col].to_numpy()).nunique().to_dict()
        artifacts[rare_key] = min_count / max(total, 1)
    pmi_table = artifacts[pmi_key]
    pmi_dict = dict(zip(pmi_table[pair_col], pmi_table['pmi'])) if len(pmi_table) else {}

    pair = df[pair_col]
    lines = pd.DataFrame({
        'freq': pair.map(artifacts[map_key]).fillna(0).to_numpy(),
        'pmi': pair.map(pmi_dict).to_numpy(dtype=float),
        'solo': (pair.map(artifacts[count_key]).fillna(0) <= 1).to_numpy(dtype=float),
    }, index=pid.to_numpy())
    lines['rare'] = (lines['freq'] < artifacts[rare_key]).astype(float)
    lines['low_pmi'] = (lines['pmi'] < pmi_threshold).astype(float)
    grouped = lines.groupby(level=0)
    out = pd.DataFrame({
        f'{pair_type}_freq_mean': grouped['freq'].mean(),
        f'{pair_type}_pmi_mean': grouped['pmi'].mean(),
        f'{pair_type}_low_pmi_ratio': grouped['low_pmi'].mean(),
        f'{pair_type}_rare_ratio': grouped['rare'].mean(),
        f'{pair_type}_solo_ratio': grouped['solo'].mean(),
    })
    usage = pd.Series(1, index=pd.MultiIndex.from_arrays([pid.to_numpy(), pair.to_numpy()])).groupby(level=[0, 1]).sum()
    share = usage / usage.groupby(level=0).transform('sum')
    out[f'{pair_type}_concentration'] = (share ** 2).groupby(level=0).sum()
    return out


def _fit_provider_reference(values, peer_group, baseline, level_features=()):
    """
    Median and spread of every feature among the baseline providers.
        peer group with MIN_PEERS or more baseline providers: own median, own spread
        MIN_PEERS_CENTER to MIN_PEERS - 1:                    own median, spread of all providers
        fewer:                                                median and spread of all providers
    Spread = the larger of 1.4826 x MAD and (90th - 10th percentile) / 2.563; both equal the standard deviation
    for a bell-shaped feature. The second keeps a feature that a tenth of the peers use heavily from flagging them all.
    """
    def spread_floor(feature):
        if feature in PROVIDER_LOG_FEATURES:
            return LOG_SPREAD_FLOOR
        if feature.endswith('_pmi_mean'):
            return 0.10
        if feature in level_features:
            return LEVEL_SPREAD_FLOOR                        # shares of a category level
        return 0.02                                          # other rates between 0 and 1

    def spread_of(members, fallback):
        mad = (members - members.median()).abs().median() * 1.4826
        mid_range = (members.quantile(0.90) - members.quantile(0.10)) / 2.563
        robust, std = pd.concat([mad, mid_range], axis=1).max(axis=1), members.std()
        out = {}
        for feature in members.columns:
            floor = spread_floor(feature)
            candidates = [robust[feature], std[feature], fallback[feature]]
            out[feature] = next((c for c in candidates if pd.notna(c) and c >= floor), floor)
        return pd.Series(out)

    pool = values.loc[baseline] if baseline.any() else values
    center = {ALL_PROVIDERS: pool.median()}
    scale = {ALL_PROVIDERS: spread_of(pool, pool.std())}
    kind = {}
    for name, members in pool.groupby(peer_group.loc[pool.index]):
        if len(members) >= MIN_PEERS:
            center[name], scale[name] = members.median(), spread_of(members, scale[ALL_PROVIDERS])
            kind[name] = 'own median and spread'
        elif len(members) >= MIN_PEERS_CENTER:
            center[name], scale[name] = members.median().fillna(center[ALL_PROVIDERS]), scale[ALL_PROVIDERS]
            kind[name] = 'own median, spread of all providers'
    return {'center': pd.DataFrame(center).T.fillna(0.0), 'scale': pd.DataFrame(scale).T.astype(float),
            'group_sizes': pool.groupby(peer_group.loc[pool.index]).size().to_dict(), 'baseline_kind': kind}


def _size_weight(lines):
    """
    Discount for the number of lines behind a provider's rates.

    sqrt(lines / (lines + SHRINK_LINES)): a provider's measured rate varies around the peer median by the peer
    spread plus its own sampling noise, which falls as lines grow. Dividing by the total keeps a provider with
    ordinary behavior equally likely to look unusual at any size. (lines / (lines + SHRINK_LINES), used before,
    discounts small providers twice and ties the score to size.)
    Below MIN_REFERENCE_LINES the weight also fades toward zero: those providers are not part of any baseline
    and are scored only so that nothing is missing from the output.
    """
    lines = np.asarray(lines, dtype=float)
    return np.sqrt(lines / (lines + SHRINK_LINES)) * np.minimum(1.0, lines / MIN_REFERENCE_LINES)


def _apply_provider_reference(values, peer_group, lines, reference):
    """Distance from the peer baseline, capped, then discounted for the number of lines (see _size_weight)."""
    group = peer_group.where(peer_group.isin(reference['center'].index), ALL_PROVIDERS)
    features = list(reference['center'].columns)
    values = values.reindex(columns=features)
    center = reference['center'].loc[group.to_numpy(), features].to_numpy()
    scale = reference['scale'].loc[group.to_numpy(), features].to_numpy()
    cap = reference.get('cap', pd.Series(Z_CAP, index=features)).reindex(features).fillna(Z_CAP).to_numpy()
    z = (values.to_numpy(dtype=float) - center) / scale
    z = np.nan_to_num(z, nan=0.0, posinf=Z_CAP, neginf=-Z_CAP)                # not measurable = at the baseline
    weight = _size_weight(lines.to_numpy())[:, None]
    return pd.DataFrame(np.clip(z, -cap, cap) * weight, index=values.index, columns=features)


def create_provider_features_df(scoring_df, hotencoding_columns, DATA_ROOT,
                                provider_id, mode='train', artifacts=None,
                                pmi_threshold=-1.0):
    """
    Provider features, peer-relative. Same call as before:
        train: returns (provider_features, artifacts)
        score: returns provider_features, aligned to artifacts['expected_features']
    Also sets artifacts['provider_raw_values']: one row per provider with its peer group, line count,
    the unscaled value of every feature and the patient-mix shares (for notes and review).
    pmi_threshold: a pair counts as low PMI below this value (-1 = half as often as chance).
    DATA_ROOT is no longer read (provider_gaps.csv is not needed).
    """
    if artifacts is None:
        artifacts = {}
    if mode == 'score' and 'provider_reference' not in artifacts:
        raise ValueError(
            "These artifacts were trained with the previous provider features (no 'provider_reference'). "
            "Retrain the provider models with this score_helper, or score them with the previous score_helper.")

    df = scoring_df
    pid = df[provider_id].astype(str)
    lines = pid.value_counts().sort_index().rename('lines')
    providers = lines.index
    raw, context = pd.DataFrame(index=providers), pd.DataFrame(index=providers)

    if 'SProv_Type' in df.columns:
        main_type = _clean_type_code(df['SProv_Type']).groupby(pid.to_numpy()).agg(lambda s: s.mode().iat[0])
        peer_group = main_type.map(PEER_GROUPS).fillna(main_type).reindex(providers)
    else:
        peer_group = pd.Series(ALL_PROVIDERS, index=providers)
    baseline = (lines >= MIN_REFERENCE_LINES)

    # Step 1: category shares (share of the provider's lines)
    ohe_columns = [c for c in hotencoding_columns if c not in PROVIDER_PAIR_COLUMNS]
    encoder, encoded = _encode_categorical(df, ohe_columns, encoder=artifacts.get('main_encoder'))
    if mode == 'train':
        artifacts['main_encoder'] = encoder
    sums = encoded.groupby(pid.to_numpy()).sum().reindex(providers)
    for root, levels in zip(ohe_columns, encoder.categories_):
        cols = [f'{root}_{level}' for level in levels]
        _level_shares(sums[cols].div(lines, axis=0), root, raw, context, mode, artifacts, baseline, peer_group)
    del encoded, sums
    gc.collect()
    mix_features = list(raw.columns)

    # Step 2: lines per visit (a visit = one patient on one service date)
    visit_lines = df[[provider_id, 'line_item_cnt', 'claim_id']].drop_duplicates()
    visit_pid = visit_lines[provider_id].astype(str)
    visit_lines = visit_lines.assign(line_item_cnt=pd.to_numeric(visit_lines['line_item_cnt'], errors='coerce').fillna(0).astype(int).astype(str))
    line_enc, line_encoded = _encode_categorical(visit_lines, ['line_item_cnt'], encoder=artifacts.get('line_item_encoder'))
    if mode == 'train':
        artifacts['line_item_encoder'] = line_enc
    visit_rows = visit_pid.value_counts().reindex(providers)
    _level_shares(line_encoded.groupby(visit_pid.to_numpy()).sum().reindex(providers).div(visit_rows, axis=0),
                  'line_item_cnt', raw, context, mode, artifacts, baseline, peer_group)

    # Step 3: how often a patient is seen in a week and in a month
    df_visit = df[[provider_id, 'MEMBER_KEY', 'weekly_provider_visit_count', 'monthly_provider_visit_count',
                   'service_week', 'service_month', 'service_year']].drop_duplicates()
    count_cols = ['weekly_provider_visit_count', 'monthly_provider_visit_count']
    df_visit[count_cols] = df_visit[count_cols].apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)
    count_pid = df_visit[provider_id].astype(str)
    visit_enc, count_encoded = _encode_categorical(df_visit, count_cols, encoder=artifacts.get('visit_count_encoder'))
    if mode == 'train':
        artifacts['visit_count_encoder'] = visit_enc
    count_shares = count_encoded.groupby(count_pid.to_numpy()).sum().reindex(providers).div(count_pid.value_counts().reindex(providers), axis=0)
    for root in count_cols:
        _level_shares(count_shares[[c for c in count_shares.columns if c.startswith(root + '_')]],
                      root, raw, context, mode, artifacts, baseline, peer_group)

    level_features = set(raw.columns)

    # Step 4: intensity, as rates that do not depend on the length of the window
    service_date = pd.to_datetime(df['SRV_BEG_CALENDAR_KEY'], errors='coerce')
    quantity = pd.to_numeric(df['QUANTITY_PAID'], errors='coerce')
    paid = pd.to_numeric(df['PMT_AMT'], errors='coerce')
    member = df['MEMBER_KEY']
    by_provider = lambda series: series.groupby(pid.to_numpy()).sum().reindex(providers)
    patient_days = pd.DataFrame({'p': pid.to_numpy(), 'm': member.to_numpy(), 'd': service_date.to_numpy()}).drop_duplicates()
    n_patient_days = patient_days.groupby('p').size().reindex(providers)
    month = service_date.dt.to_period('M').astype(str)
    n_patient_months = pd.DataFrame({'p': pid.to_numpy(), 'm': member.to_numpy(), 'mo': month.to_numpy()}).drop_duplicates().groupby('p').size().reindex(providers)
    total_quantity, total_paid = by_provider(quantity), by_provider(paid)
    window_months = max(1.0, (service_date.max() - service_date.min()).days / 30.44)

    raw['avg_qty_per_claim_line'] = total_quantity / lines
    raw['avg_qty_per_service_day'] = total_quantity / n_patient_days          # per patient service date
    raw['avg_qty_per_patient_month'] = total_quantity / n_patient_months
    raw['avg_paid_per_claim_line'] = total_paid / lines
    raw['avg_paid_per_patient_month'] = total_paid / n_patient_months
    raw['visits_per_patient_month'] = n_patient_days / n_patient_months
    raw['avg_lines_per_visit'] = lines / n_patient_days
    raw['average_weekly_provider_visit_count'] = pd.to_numeric(df['weekly_provider_visit_count'], errors='coerce').groupby(pid.to_numpy()).mean().reindex(providers)
    raw['average_monthly_provider_visit_count'] = pd.to_numeric(df['monthly_provider_visit_count'], errors='coerce').groupby(pid.to_numpy()).mean().reindex(providers)
    raw['is_major_holiday_service'] = pd.to_numeric(df['is_major_holiday_service'], errors='coerce').groupby(pid.to_numpy()).mean().reindex(providers)
    lines_per_month = (lines / window_months).rename('lines_per_month')   # size: saved for review, not a model input

    patient_days = patient_days.sort_values(['p', 'm', 'd'])
    gap = patient_days.groupby(['p', 'm'])['d'].diff().dt.days
    raw['prov_visit_gap_days_median'] = gap.groupby(patient_days['p']).median().reindex(providers)

    # Step 5: units and paid amount per line against what is usual for the same procedure code.
    # Geometric mean of the line ratios, each limited to 1/RATIO_LIMIT .. RATIO_LIMIT, so that a code billed per
    # milligram by one provider and per injection by another, or a code with a tiny usual payment, cannot
    # dominate. Lines paid $0 are left out of the paid ratio.
    code = df['PROC_CD'].astype(str)
    positive_quantity, positive_paid = quantity.where(quantity > 0), paid.where(paid > 0)
    if mode == 'train':
        per_provider_code = pd.DataFrame({'q': positive_quantity.to_numpy(), 'a': positive_paid.to_numpy()}).groupby([code.to_numpy(), pid.to_numpy()]).median()
        usual = per_provider_code.groupby(level=0).median()                   # median of provider medians
        usual = usual[code.value_counts().reindex(usual.index) >= MIN_CODE_LINES]
        cost_per_unit = (paid.groupby(code.to_numpy()).sum() / quantity.groupby(code.to_numpy()).sum().replace(0, np.nan)).dropna()
        artifacts['provider_code_reference'] = {
            'usual_units': usual['q'][usual['q'] > 0].to_dict(),
            'usual_paid': usual['a'][usual['a'] > 0].to_dict(),
            'high_cost_codes': cost_per_unit[cost_per_unit >= cost_per_unit.quantile(0.90)].index.tolist(),
        }
    code_ref = artifacts['provider_code_reference']
    for name, amount, usual_key in (('units_vs_usual_for_code', positive_quantity, 'usual_units'),
                                    ('paid_vs_usual_for_code', positive_paid, 'usual_paid')):
        ratio = (amount / code.map(code_ref[usual_key])).clip(1 / RATIO_LIMIT, RATIO_LIMIT)
        raw[name] = np.exp(np.log(ratio).groupby(pid.to_numpy()).mean()).reindex(providers)
    raw['high_cost_spend_ratio'] = by_provider(paid.where(code.isin(code_ref['high_cost_codes']), 0)) / total_paid.replace(0, np.nan)
    code_use = pd.Series(1, index=pd.MultiIndex.from_arrays([pid.to_numpy(), code.to_numpy()])).groupby(level=[0, 1]).sum()
    raw['proc_code_concentration'] = ((code_use / code_use.groupby(level=0).transform('sum')) ** 2).groupby(level=0).sum().reindex(providers)

    # Step 6: diagnosis + procedure and modifier + procedure pairs
    for pair_col, comp_cols, map_key, pmi_key in [
        ('diag_cd_1_proc_cd_pair', ('DIAG_CD_1', 'PROC_CD'), 'diag_pair_freq_map', 'diag_pair_pmi_table'),
        ('procmodif_proc_pair', ('proc_mod_grouped', 'PROC_CD'), 'proc_mod_pair_freq_map', 'proc_mod_pair_pmi_table'),
    ]:
        if pair_col in df.columns:
            pair_features = _provider_pair_features(df, pid, pair_col, comp_cols, mode, artifacts, map_key, pmi_key, pmi_threshold)
            raw = raw.join(pair_features.reindex(providers))

    # Step 7: what the two upstream notebooks found, as shares of the provider's lines
    upstream = {}
    flags = {}
    for source, name in [('proccodeproportionzscore', 'pct_lines_procedure_above_peers'),
                         ('qtyproportionzscore', 'pct_lines_quantity_mix_above_peers'),
                         ('modcodeproportionzscore', 'pct_lines_modifier_above_peers')]:
        if source in df.columns:
            flags[name] = (pd.to_numeric(df[source], errors='coerce') > UPSTREAM_OUTLIER_Z).astype(float)
    line_z = [c for c in ('global_procedure_zscore', 'procedure_volume_zscore', 'reservation_qty_zscore') if c in df.columns]
    if line_z:
        flags['pct_lines_high_quantity'] = (df[line_z].apply(pd.to_numeric, errors='coerce').max(axis=1) > UPSTREAM_OUTLIER_Z).astype(float)
    for name, flag in flags.items():
        upstream[name] = flag.groupby(pid.to_numpy()).mean()
    if len(flags) >= 2:
        upstream['pct_lines_multi_flag'] = (sum(flags.values()) >= 2).astype(float).groupby(pid.to_numpy()).mean()
    for flag_col, limit_col, name in [('quantity_exceeds_policy', 'has_qty_limit', 'qty_limit_violation_rate'),
                                      ('frequency_exceeds_policy', 'has_freq_limit', 'freq_limit_violation_rate')]:
        if flag_col in df.columns and limit_col in df.columns:
            limited = by_provider(_as_flag(df[limit_col]))
            upstream[name] = by_provider(_as_flag(df[flag_col])) / limited.replace(0, np.nan)
    if 'qty_utilization_ratio' in df.columns and 'has_qty_limit' in df.columns:
        has_limit = _as_flag(df['has_qty_limit']) > 0
        upstream['avg_qty_utilization_ratio'] = pd.to_numeric(df['qty_utilization_ratio'], errors='coerce').where(has_limit).groupby(pid.to_numpy()).mean()
    for source, name in [('primary_pair_rare', 'pct_lines_rare_primary_pair'), ('any_rare_secondary', 'pct_lines_rare_secondary_pair')]:
        if source in df.columns:
            upstream[name] = _as_flag(df[source]).groupby(pid.to_numpy()).mean()
    for name, values in upstream.items():
        raw[name] = values.reindex(providers)
    upstream_columns = ['proccodeproportionzscore', 'qtyproportionzscore', 'modcodeproportionzscore',
                        'global_procedure_zscore', 'procedure_volume_zscore', 'reservation_qty_zscore',
                        'quantity_exceeds_policy', 'has_qty_limit', 'frequency_exceeds_policy', 'has_freq_limit',
                        'qty_utilization_ratio', 'primary_pair_rare', 'any_rare_secondary']
    if mode == 'train':
        artifacts['provider_upstream_features'] = sorted(upstream)
        artifacts['provider_upstream_columns'] = [c for c in upstream_columns if c in df.columns]
    else:
        absent = [c for c in artifacts.get('provider_upstream_columns', []) if c not in df.columns]
        if absent:
            print(f"WARNING: the scoring data lacks columns the training data had: {absent}. The features built from them "
                  "are incomplete or set to the peer baseline. Build the scoring file with the same upstream notebooks as the training file.")

    # Step 8: place every value against the peer baseline
    raw = raw.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    values = raw.copy()
    for feature in values.columns.intersection(list(PROVIDER_LOG_FEATURES)):
        values[feature] = np.log(values[feature].clip(lower=1e-6))
    if mode == 'train':
        values = values.dropna(axis=1, how='all')
        artifacts['provider_reference'] = _fit_provider_reference(values, peer_group, baseline, level_features)
        artifacts['provider_reference']['cap'] = pd.Series(
            [Z_CAP_MIX if c in mix_features else Z_CAP for c in values.columns], index=values.columns)
        artifacts['thresholds'] = {'global': MIN_LEVEL_MEAN_SHARE}
        artifacts['filtered_cols'] = list(values.columns)
    provider_features = _apply_provider_reference(values, peer_group, lines, artifacts['provider_reference'])
    provider_features.insert(0, provider_id, provider_features.index)
    provider_features = provider_features.reset_index(drop=True)

    raw_values = pd.concat([peer_group.rename('peer_group'), lines, lines_per_month, raw, context.add_prefix('patient_mix_')], axis=1)
    raw_values.insert(0, provider_id, raw_values.index)
    artifacts['provider_raw_values'] = raw_values.reset_index(drop=True)

    if mode == 'train':
        artifacts['expected_features'] = list(provider_features.columns)
        return provider_features, artifacts
    expected = artifacts.get('expected_features')
    if expected:
        provider_features = _align_to_expected(provider_features, expected, provider_id)
    return provider_features


# PROCEDURE CODE FEATURES

def create_procedure_code_features(df, provider_features, provider_id):
    """
    Kept so existing notebook calls still work; returns provider_features unchanged.
    The high-cost measure now lives in create_provider_features_df (high_cost_spend_ratio), with the
    list of high-cost codes fixed in training instead of being recomputed from each scoring extract.
    """
    return provider_features


# PATIENT PERSPECTIVE

def create_patient_features_df(scoring_df, hotencoding_columns, member_id,
                               provider_id, mode='train', artifacts=None,
                               use_pmi=False, pmi_threshold=0.5):
    if artifacts is None:
        artifacts = {}
    if mode != 'legacy':
        _validate_mode(mode, artifacts)

    df_for_encode = scoring_df.copy()
    if use_pmi:
        if mode == 'train':
            df_for_encode, pmi_diag, _ = filter_pairs_by_pmi(
                df_for_encode, 'diag_cd_1_proc_cd_pair',
                ('DIAG_CD_1', 'PROC_CD'), pmi_threshold)
            df_for_encode, pmi_mod, _ = filter_pairs_by_pmi(
                df_for_encode, 'procmodif_proc_pair',
                ('proc_mod_grouped', 'PROC_CD'), pmi_threshold)
            artifacts['pmi_diag_table'] = pmi_diag
            artifacts['pmi_mod_table'] = pmi_mod
        else:
            df_for_encode, _, _ = filter_pairs_by_pmi(
                df_for_encode, 'diag_cd_1_proc_cd_pair',
                ('DIAG_CD_1', 'PROC_CD'),
                pmi_table=artifacts.get('pmi_diag_table'))
            df_for_encode, _, _ = filter_pairs_by_pmi(
                df_for_encode, 'procmodif_proc_pair',
                ('proc_mod_grouped', 'PROC_CD'),
                pmi_table=artifacts.get('pmi_mod_table'))

    saved_encoder = artifacts.get('main_encoder')
    encoder, encoded_features_df = _encode_categorical(
        df_for_encode, hotencoding_columns, encoder=saved_encoder)
    if mode == 'train':
        artifacts['main_encoder'] = encoder
    del df_for_encode
    gc.collect()

    df_merged = pd.concat([
        scoring_df[[member_id, 'QUANTITY_PAID', 'PMT_AMT',
                    'is_major_holiday_service']].reset_index(drop=True),
        encoded_features_df.reset_index(drop=True),
    ], axis=1)
    df_merged[member_id] = df_merged[member_id].astype(str)

    binary_prefixes = ['GENDER_', 'METRO_RURAL_', 'RESERVATION_IND_',
                       'patient_age_group_medicaid_']
    agg_dict = {}
    for col in encoded_features_df.columns:
        agg_dict[col] = 'max' if any(col.startswith(p) for p in binary_prefixes) else 'sum'
    agg_dict['QUANTITY_PAID'] = 'sum'
    agg_dict['PMT_AMT'] = 'sum'
    agg_dict['is_major_holiday_service'] = 'sum'
    patient_features = df_merged.groupby(member_id).agg(agg_dict).reset_index()
    del encoded_features_df, df_merged
    gc.collect()

    patient_features.rename(columns={
        'QUANTITY_PAID': 'total_quantity_paid', 'PMT_AMT': 'total_amount_paid'}, inplace=True)

    nunique_df = scoring_df.groupby(member_id).agg({
        provider_id: 'nunique', 'PROC_CD': 'nunique',
        'DIAG_CD_1': 'nunique', 'DIAG_CD_2': 'nunique',
        'DIAG_CD_3': 'nunique', 'DIAG_CD_4': 'nunique',
        'proc_cd_category': 'nunique',
    }).reset_index().rename(columns={
        provider_id: 'num_unique_providers', 'PROC_CD': 'num_unique_proc_codes',
        'DIAG_CD_1': 'num_unique_diag1_codes', 'DIAG_CD_2': 'num_unique_diag2_codes',
        'DIAG_CD_3': 'num_unique_diag3_codes', 'DIAG_CD_4': 'num_unique_diag4_codes',
        'proc_cd_category': 'unique_proc_group_count',
    })
    nunique_df[member_id] = nunique_df[member_id].astype(str)
    patient_features[member_id] = patient_features[member_id].astype(str)
    patient_features = patient_features.merge(nunique_df, on=member_id, how='left')
    patient_features.drop(columns=['total_amount_paid'], inplace=True, errors='ignore')

    df_lines = scoring_df[[provider_id, member_id, 'line_item_cnt', 'claim_id']].drop_duplicates()
    saved_line_enc = artifacts.get('line_item_encoder')
    line_enc, line_encoded_df = _encode_categorical(
        df_lines, ['line_item_cnt'], encoder=saved_line_enc)
    if mode == 'train':
        artifacts['line_item_encoder'] = line_enc
    line_encoded_df[member_id] = df_lines[member_id].reset_index(drop=True)
    line_encoded_df[member_id] = line_encoded_df[member_id].astype(str)
    line_agg = line_encoded_df.groupby(member_id).sum().reset_index()
    patient_features = patient_features.merge(line_agg, on=member_id, how='left')

    patient_features = _remove_nan_columns(patient_features)

    if mode == 'train':
        rare_t, glob_t = get_patient_threshold(patient_features)
        artifacts['thresholds'] = {'rare': rare_t, 'global': glob_t}
    else:
        thresholds = artifacts.get('thresholds', {})
        rare_t = thresholds.get('rare', 0.008)
        glob_t = thresholds.get('global', 0.01)

    saved_diag = artifacts.get('survived_diag_proc_cols')
    patient_features, survived_diag = _bucket_rare_pairs(
        patient_features, DIAG_PROC_PREFIX, rare_t,
        survived_cols=saved_diag if mode == 'score' else None)
    if mode == 'train':
        artifacts['survived_diag_proc_cols'] = survived_diag

    saved_mod = artifacts.get('survived_proc_mod_cols')
    patient_features, survived_mod = _bucket_rare_pairs(
        patient_features, PROC_MOD_PREFIX, rare_t,
        survived_cols=saved_mod if mode == 'score' else None)
    if mode == 'train':
        artifacts['survived_proc_mod_cols'] = survived_mod

    retain_prefixes = [member_id, 'proc_cd_category_', 'COS_DESC_', 'POS_DESC_']
    saved_filtered = artifacts.get('filtered_cols')
    patient_features, filtered_cols = _frequency_filter(
        patient_features, retain_prefixes, glob_t,
        filtered_cols=saved_filtered if mode == 'score' else None)
    if mode == 'train':
        artifacts['filtered_cols'] = filtered_cols

    patient_features = _drop_diagnostic_hierarchy(patient_features)
    patient_features = patient_features.fillna(0)

    if mode == 'train':
        artifacts['expected_features'] = list(patient_features.columns)
        return patient_features, artifacts
    else:
        expected = artifacts.get('expected_features')
        if expected:
            patient_features = _align_to_expected(patient_features, expected, member_id)
        return patient_features


def create_patient_level_qty_features(df, patient_features, provider_id, member_id):
    """
    Appends per-patient quantity ratio features.
    FIX: _safe_divide prevents inf when denominators are zero.
    """
    qty_df = df.groupby(member_id).agg(
        total_quantity=('QUANTITY_PAID', 'sum'),
        nunique_service_dates=('SRV_BEG_CALENDAR_KEY', 'nunique'),
        nunique_providers=(provider_id, 'nunique'),
        nunique_claim_lines=('UNIQUE_KEY', 'nunique'),
    ).reset_index()
    qty_df[member_id] = qty_df[member_id].astype(str)
    qty_df['avg_qty_per_service_day'] = _safe_divide(qty_df['total_quantity'], qty_df['nunique_service_dates'])
    qty_df['avg_qty_per_provider']    = _safe_divide(qty_df['total_quantity'], qty_df['nunique_providers'])
    qty_df['avg_qty_per_claim_line']  = _safe_divide(qty_df['total_quantity'], qty_df['nunique_claim_lines'])
    patient_features = patient_features.merge(
        qty_df[[member_id, 'avg_qty_per_service_day',
                'avg_qty_per_provider', 'avg_qty_per_claim_line']],
        on=member_id, how='left').fillna(0)
    patient_features = _drop_diagnostic_hierarchy(patient_features)
    return patient_features


# VISIT PERSPECTIVE

def create_visit_features_df(train_df, hotencoding_columns, key,
                             mode='train', artifacts=None,
                             use_pmi=False, pmi_threshold=0.5):
    if artifacts is None:
        artifacts = {}
    if mode != 'legacy':
        _validate_mode(mode, artifacts)

    df_for_encode = train_df.copy()
    if use_pmi:
        if mode == 'train':
            df_for_encode, pmi_diag, _ = filter_pairs_by_pmi(
                df_for_encode, 'diag_cd_1_proc_cd_pair',
                ('DIAG_CD_1', 'PROC_CD'), pmi_threshold)
            df_for_encode, pmi_mod, _ = filter_pairs_by_pmi(
                df_for_encode, 'procmodif_proc_pair',
                ('proc_mod_grouped', 'PROC_CD'), pmi_threshold)
            artifacts['pmi_diag_table'] = pmi_diag
            artifacts['pmi_mod_table'] = pmi_mod
        else:
            df_for_encode, _, _ = filter_pairs_by_pmi(
                df_for_encode, 'diag_cd_1_proc_cd_pair',
                ('DIAG_CD_1', 'PROC_CD'),
                pmi_table=artifacts.get('pmi_diag_table'))
            df_for_encode, _, _ = filter_pairs_by_pmi(
                df_for_encode, 'procmodif_proc_pair',
                ('proc_mod_grouped', 'PROC_CD'),
                pmi_table=artifacts.get('pmi_mod_table'))

    saved_encoder = artifacts.get('main_encoder')
    encoder, encoded_features_df = _encode_categorical(
        df_for_encode, hotencoding_columns, encoder=saved_encoder)
    if mode == 'train':
        artifacts['main_encoder'] = encoder

    ohe_with_key = pd.concat([train_df[[key]], encoded_features_df], axis=1)
    ohe_cols = encoded_features_df.columns.tolist()
    visit_features = ohe_with_key.groupby(key)[ohe_cols].sum().reset_index()

    binary_prefixes = ['POS_DESC_', 'CLM_TYP_DESC_', 'ENC_CLM_IND_', 'COS_DESC_',
                       'GENDER_', 'METRO_RURAL_', 'RESERVATION_IND_',
                       'patient_age_group_medicaid_']
    bin_cols = [c for c in visit_features.columns
                if any(c.startswith(p) for p in binary_prefixes)]
    if bin_cols:
        visit_features[bin_cols] = (visit_features[bin_cols] > 0).astype(int)

    basic_agg = train_df.groupby(key).agg(
        total_quantity_paid=('QUANTITY_PAID', 'sum'),
        total_amount_paid=('PMT_AMT', 'sum'),
        nunique_proc_group_count=('proc_cd_category', 'nunique'),
    ).reset_index()
    visit_features = visit_features.merge(basic_agg, on=key, how='left').fillna(0)

    del encoded_features_df
    gc.collect()

    visit_features = _remove_nan_columns(visit_features)

    if mode == 'train':
        rare_t, glob_t = get_visit_claim_threshold(visit_features)
        artifacts['thresholds'] = {'rare': rare_t, 'global': glob_t}
    else:
        thresholds = artifacts.get('thresholds', {})
        rare_t = thresholds.get('rare', 0.002)
        glob_t = thresholds.get('global', 0.004)

    saved_diag = artifacts.get('survived_diag_proc_cols')
    visit_features, survived_diag = _bucket_rare_pairs(
        visit_features, DIAG_PROC_PREFIX, rare_t,
        survived_cols=saved_diag if mode == 'score' else None)
    if mode == 'train':
        artifacts['survived_diag_proc_cols'] = survived_diag

    saved_mod = artifacts.get('survived_proc_mod_cols')
    visit_features, survived_mod = _bucket_rare_pairs(
        visit_features, PROC_MOD_PREFIX, rare_t,
        survived_cols=saved_mod if mode == 'score' else None)
    if mode == 'train':
        artifacts['survived_proc_mod_cols'] = survived_mod

    retain_prefixes = [key, 'proc_cd_category_', 'line_item_cnt_',
                       'COS_DESC_', 'POS_DESC_']
    saved_filtered = artifacts.get('filtered_cols')
    visit_features, filtered_cols = _frequency_filter(
        visit_features, retain_prefixes, glob_t,
        filtered_cols=saved_filtered if mode == 'score' else None)
    if mode == 'train':
        artifacts['filtered_cols'] = filtered_cols

    visit_features = _drop_diagnostic_hierarchy(visit_features)
    visit_features = visit_features.fillna(0)

    if mode == 'train':
        artifacts['expected_features'] = list(visit_features.columns)
        return visit_features, artifacts
    else:
        expected = artifacts.get('expected_features')
        if expected:
            visit_features = _align_to_expected(visit_features, expected, key)
        return visit_features


# CLAIM PERSPECTIVE

def create_claim_features_df(scoring_df, hotencoding_columns, key,
                             mode='train', artifacts=None,
                             use_pmi=False, pmi_threshold=0.5):
    if artifacts is None:
        artifacts = {}
    if mode != 'legacy':
        _validate_mode(mode, artifacts)

    df_for_encode = scoring_df.copy()
    if use_pmi:
        if mode == 'train':
            df_for_encode, pmi_diag, _ = filter_pairs_by_pmi(
                df_for_encode, 'diag_cd_1_proc_cd_pair',
                ('DIAG_CD_1', 'PROC_CD'), pmi_threshold)
            df_for_encode, pmi_mod, _ = filter_pairs_by_pmi(
                df_for_encode, 'procmodif_proc_pair',
                ('proc_mod_grouped', 'PROC_CD'), pmi_threshold)
            artifacts['pmi_diag_table'] = pmi_diag
            artifacts['pmi_mod_table'] = pmi_mod
        else:
            df_for_encode, _, _ = filter_pairs_by_pmi(
                df_for_encode, 'diag_cd_1_proc_cd_pair',
                ('DIAG_CD_1', 'PROC_CD'),
                pmi_table=artifacts.get('pmi_diag_table'))
            df_for_encode, _, _ = filter_pairs_by_pmi(
                df_for_encode, 'procmodif_proc_pair',
                ('proc_mod_grouped', 'PROC_CD'),
                pmi_table=artifacts.get('pmi_mod_table'))

    saved_encoder = artifacts.get('main_encoder')
    encoder, encoded_features_df = _encode_categorical(
        df_for_encode, hotencoding_columns, encoder=saved_encoder)
    if mode == 'train':
        artifacts['main_encoder'] = encoder

    claim_features = pd.concat([
        scoring_df[[key, 'QUANTITY_PAID', 'PMT_AMT']].reset_index(drop=True),
        encoded_features_df.reset_index(drop=True),
    ], axis=1)
    claim_features[key] = claim_features[key].astype(str)
    del encoded_features_df, df_for_encode
    gc.collect()

    claim_features = _remove_nan_columns(claim_features)

    if mode == 'train':
        rare_t, glob_t = get_visit_claim_threshold(claim_features)
        artifacts['thresholds'] = {'rare': rare_t, 'global': glob_t}
    else:
        thresholds = artifacts.get('thresholds', {})
        rare_t = thresholds.get('rare', 0.002)
        glob_t = thresholds.get('global', 0.004)

    saved_diag = artifacts.get('survived_diag_proc_cols')
    claim_features, survived_diag = _bucket_rare_pairs(
        claim_features, DIAG_PROC_PREFIX, rare_t,
        survived_cols=saved_diag if mode == 'score' else None)
    if mode == 'train':
        artifacts['survived_diag_proc_cols'] = survived_diag

    saved_mod = artifacts.get('survived_proc_mod_cols')
    claim_features, survived_mod = _bucket_rare_pairs(
        claim_features, PROC_MOD_PREFIX, rare_t,
        survived_cols=saved_mod if mode == 'score' else None)
    if mode == 'train':
        artifacts['survived_proc_mod_cols'] = survived_mod

    retain_prefixes = [key, 'proc_cd_category_', 'COS_DESC_', 'POS_DESC_']
    saved_filtered = artifacts.get('filtered_cols')
    claim_features, filtered_cols = _frequency_filter(
        claim_features, retain_prefixes, glob_t,
        filtered_cols=saved_filtered if mode == 'score' else None)
    if mode == 'train':
        artifacts['filtered_cols'] = filtered_cols

    claim_features = _drop_diagnostic_hierarchy(claim_features)
    claim_features = claim_features.fillna(0)

    if mode == 'train':
        artifacts['expected_features'] = list(claim_features.columns)
        return claim_features, artifacts
    else:
        expected = artifacts.get('expected_features')
        if expected:
            claim_features = _align_to_expected(claim_features, expected, key)
        return claim_features
    