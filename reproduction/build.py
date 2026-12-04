'''Build the FMCSA new-carrier 24-month crash cohort splits.

Frozen task: at the date a USDOT census record is added, will that carrier have
a federally recordable crash reported within 730 days? Only the FMCSA Company
Census File and Crash File are read, both through source_io.fetch.
'''

from __future__ import annotations

import pathlib
import re
from urllib.parse import urlencode

import pandas as pd

from source_io import fetch

CENSUS_ENDPOINT = 'https://data.transportation.gov/resource/az4n-8mr2.csv'
CRASH_ENDPOINT = 'https://data.transportation.gov/resource/aayw-vxb3.csv'

CENSUS_WANT = [
    'dot_number', 'add_date', 'mcs150_date', 'status_code', 'carrier_operation',
    'carship', 'power_units', 'truck_units', 'bus_units', 'total_drivers',
    'total_cdl', 'hm_ind', 'phy_country', 'phy_state', 'crgo_genfreight',
    'crgo_passengers', 'mcs150_mileage', 'prior_revoke_flag',
]
CENSUS_REQUIRED = [
    'dot_number', 'add_date', 'mcs150_date', 'carrier_operation', 'carship',
    'power_units', 'truck_units', 'bus_units', 'total_drivers', 'total_cdl',
    'hm_ind', 'phy_country', 'phy_state', 'crgo_genfreight', 'crgo_passengers',
    'mcs150_mileage', 'prior_revoke_flag',
]

CRASH_WANT = ['dot_number', 'report_date', 'federal_recordable']
CRASH_REQUIRED = ['dot_number', 'report_date', 'federal_recordable']

COHORT_FIRST_DAY = pd.Timestamp('2020-01-01')
COHORT_LAST_DAY = pd.Timestamp('2023-12-31')
HORIZON_DAYS = 730
PRIOR_DAYS = 730
PAGE_LIMIT = 50000
MAX_PAGES = 160

TRAIN_END = pd.Timestamp('2022-01-01')
EVAL_START = pd.Timestamp('2022-01-31')
EVAL_END = pd.Timestamp('2023-01-01')
HOLDOUT_START = pd.Timestamp('2023-01-31')
HOLDOUT_END = pd.Timestamp('2024-01-01')

TARGET = 'crash_24m'
STRING_FEATURES = [
    'carrier_operation', 'carship', 'hm_ind', 'phy_state',
    'crgo_genfreight', 'crgo_passengers',
]
COUNT_FEATURES = [
    'power_units', 'truck_units', 'bus_units', 'total_drivers',
    'total_cdl', 'mcs150_mileage',
]
FEATURE_COLUMNS = [
    'carrier_operation', 'carship', 'power_units', 'truck_units', 'bus_units',
    'total_drivers', 'total_cdl', 'hm_ind', 'phy_state', 'crgo_genfreight',
    'crgo_passengers', 'mcs150_mileage', 'add_month', 'add_dow',
]
OUTPUT_COLUMNS = ['dot_number', 'add_date'] + FEATURE_COLUMNS + [TARGET]


def _read_csv(path):
    return pd.read_csv(
        path, dtype=str, keep_default_na=False, na_filter=False, low_memory=False
    )


def _date_style(value):
    text = str(value).strip()
    if re.fullmatch(r'\d{8}', text):
        return 'compact'
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}([T ].*)?', text):
        return 'iso'
    return None


def _date_keys(values):
    text = values.fillna('').astype(str).str.strip()
    parts = text.str.extract(r'^(\d{4})[-/]?(\d{2})[-/]?(\d{2})', expand=True)
    keys = parts[0].fillna('') + parts[1].fillna('') + parts[2].fillna('')
    valid = keys.str.fullmatch(r'\d{8}').fillna(False).astype(bool)
    return keys.where(valid, None)


def _dot_series(values):
    text = values.fillna('').astype(str).str.strip().str.replace(',', '', regex=False)
    text = text.str.replace(r'\.0+$', '', regex=True)
    digits = text.str.replace(r'[^0-9]', '', regex=True)
    trimmed = digits.str.lstrip('0')
    normalised = trimmed.where(trimmed.str.len() > 0, '0')
    return normalised.where(digits.str.len() > 0, None)


def _probe(endpoint, cache, tag, problems):
    url = endpoint + '?' + urlencode({'$limit': 2})
    try:
        raw = _read_csv(fetch(url, cache, tag + '-probe.csv'))
    except Exception as exc:
        problems.append('probe member raised {0}: {1}'.format(type(exc).__name__, exc))
        return None
    if len(raw) == 0:
        problems.append('probe member returned no rows')
        return None
    return raw


def _range_clause(field, start, end, style):
    if style == 'compact':
        return "{0} between '{1}' and '{2}'".format(
            field, start.strftime('%Y%m%d'), end.strftime('%Y%m%d'))
    return "{0} between '{1}' and '{2}'".format(
        field, start.strftime('%Y-%m-%dT%H:%M:%S'), end.strftime('%Y-%m-%dT%H:%M:%S'))


def _stream(endpoint, select, where, order, cache, tag, hook):
    frames = []
    seen = 0
    pages = 0
    complete = False
    problems = []
    for page in range(MAX_PAGES):
        params = {'$limit': PAGE_LIMIT, '$offset': page * PAGE_LIMIT}
        if select:
            params['$select'] = select
        if where:
            params['$where'] = where
        if order:
            params['$order'] = order
        url = endpoint + '?' + urlencode(params)
        member = '{0}-{1:05d}.csv'.format(tag, page)
        try:
            raw = _read_csv(fetch(url, cache, member))
        except Exception as exc:
            problems.append('{0} raised {1}: {2}'.format(
                member, type(exc).__name__, exc))
            break
        pages += 1
        if len(raw) == 0:
            complete = True
            break
        seen += len(raw)
        chunk = hook(raw)
        if chunk is not None and len(chunk) > 0:
            frames.append(chunk)
        if len(raw) < PAGE_LIMIT:
            complete = True
            break
    frame = pd.concat(frames, ignore_index=True) if frames else None
    return frame, seen, complete, pages, problems


def _census_page(raw, state):
    frame = raw.rename(columns=lambda name: str(name).strip().lower())
    state['headers'] = list(frame.columns)
    for name in CENSUS_WANT:
        if name not in frame.columns:
            frame[name] = ''
    add_keys = _date_keys(frame['add_date'])
    mcs_keys = _date_keys(frame['mcs150_date'])
    add_dt = pd.to_datetime(add_keys, format='%Y%m%d', errors='coerce')
    total = len(frame)
    state['rows'] = state.get('rows', 0) + total

    keep = add_dt.notna()
    state['date_ok'] = state.get('date_ok', 0) + int(keep.sum())
    same_day = add_keys.fillna('').eq(mcs_keys.fillna('')) & add_keys.notna()
    keep = keep & same_day
    state['equal_date'] = state.get('equal_date', 0) + int(keep.sum())
    keep = keep & add_dt.ge(COHORT_FIRST_DAY) & add_dt.le(COHORT_LAST_DAY)
    state['cohort_window'] = state.get('cohort_window', 0) + int(keep.sum())

    carship = frame['carship'].str.strip().str.upper()
    keep = keep & carship.str.contains('C', na=False)
    state['carrier_code'] = state.get('carrier_code', 0) + int(keep.sum())

    power = pd.to_numeric(frame['power_units'], errors='coerce')
    keep = keep & power.ge(1)
    state['has_unit'] = state.get('has_unit', 0) + int(keep.sum())

    country = frame['phy_country'].str.strip().str.upper()
    pre_country = keep
    in_us = country.eq('US')
    keep = keep & in_us
    state['us'] = state.get('us', 0) + int(keep.sum())

    bucket = state.setdefault('non_us', {})
    foreign = country[pre_country & ~in_us]
    for code, count in foreign.value_counts().head(6).items():
        label = str(code).strip() if str(code).strip() else 'blank'
        bucket[label] = bucket.get(label, 0) + int(count)

    before = int(keep.sum())
    revoke = frame['prior_revoke_flag'].str.strip().str.upper()
    kept = keep & revoke.ne('Y')
    state['kept'] = state.get('kept', 0) + int(kept.sum())
    state['revoked'] = state.get('revoked', 0) + (before - int(kept.sum()))

    subset = frame.loc[kept]
    selected = pd.DataFrame({
        'dot_number': _dot_series(subset['dot_number']),
        'add_key': add_keys.loc[kept],
        'add_dt': add_dt.loc[kept],
        'carrier_operation': subset['carrier_operation'].str.strip(),
        'carship': carship.loc[kept],
        'power_units': power.loc[kept],
        'truck_units': subset['truck_units'].str.strip(),
        'bus_units': subset['bus_units'].str.strip(),
        'total_drivers': subset['total_drivers'].str.strip(),
        'total_cdl': subset['total_cdl'].str.strip(),
        'hm_ind': subset['hm_ind'].str.strip(),
        'phy_state': subset['phy_state'].str.strip(),
        'crgo_genfreight': subset['crgo_genfreight'].str.strip(),
        'crgo_passengers': subset['crgo_passengers'].str.strip(),
        'mcs150_mileage': subset['mcs150_mileage'].str.strip(),
    })
    return selected[selected['dot_number'].notna()]


def _crash_page(raw, state, wanted):
    frame = raw.rename(columns=lambda name: str(name).strip().lower())
    state['headers'] = list(frame.columns)
    for name in CRASH_WANT:
        if name not in frame.columns:
            frame[name] = ''
    dots = _dot_series(frame['dot_number'])
    keys = _date_keys(frame['report_date'])
    report_dt = pd.to_datetime(keys, format='%Y%m%d', errors='coerce')
    recordable = frame['federal_recordable'].str.strip().str.upper()
    state['rows'] = state.get('rows', 0) + len(frame)
    valid = report_dt.notna()
    if bool(valid.any()):
        page_min = report_dt.min()
        page_max = report_dt.max()
        state['min_dt'] = page_min if state.get('min_dt') is None else min(state['min_dt'], page_min)
        state['max_dt'] = page_max if state.get('max_dt') is None else max(state['max_dt'], page_max)
    keep = valid & dots.isin(wanted)
    chunk = pd.DataFrame({
        'dot_number': dots.loc[keep],
        'report_key': keys.loc[keep],
        'recordable': recordable.loc[keep],
    })
    state['matched'] = state.get('matched', 0) + len(chunk)
    return chunk


def _check(name, field, observed, expected, passed, kind=None):
    item = {
        'check': name,
        'field': field,
        'observed': str(observed)[:900],
        'expected': str(expected),
        'passed': bool(passed),
    }
    if kind is not None:
        item['kind'] = kind
    return item


def _guard(checks, member):
    failed = [item for item in checks if not item['passed']]
    if not failed:
        return
    parts = []
    for item in failed[:6]:
        parts.append(
            'check {0} on member {1}: property {2}; observed {3}; expected {4}'.format(
                item['check'], member, item.get('field', ''),
                item['observed'], item['expected']))
    raise AssertionError(' | '.join(parts)[:4000])


def _output_frame(part):
    frame = pd.DataFrame(index=part.index)
    frame['dot_number'] = part['dot_number'].astype(str)
    frame['add_date'] = part['add_dt'].dt.strftime('%Y-%m-%d')
    for name in STRING_FEATURES:
        frame[name] = part[name].fillna('').astype(str).str.strip()
    for name in COUNT_FEATURES:
        text = part[name].fillna('').astype(str).str.strip()
        numbers = pd.to_numeric(text, errors='coerce')
        clean = numbers.dropna()
        whole = bool(len(clean) > 0 and ((clean % 1) == 0).all())
        if whole:
            frame[name] = numbers.astype('Int64')
        else:
            frame[name] = numbers
    frame['add_month'] = part['add_dt'].dt.strftime('%Y-%m')
    frame['add_dow'] = part['add_dt'].dt.dayofweek.astype('int64')
    frame[TARGET] = part[TARGET].astype('int64')
    ordered = frame.sort_values(['add_date', 'dot_number'], kind='mergesort')
    return ordered.reset_index(drop=True)[OUTPUT_COLUMNS]


def build(output: pathlib.Path, cache: pathlib.Path):
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    checks = []

    census_probe_notes = []
    census_probe = _probe(CENSUS_ENDPOINT, cache, 'census', census_probe_notes)
    if census_probe is None:
        raise AssertionError(
            ('Company Census File probe failed; ' + '; '.join(census_probe_notes))[:4000])
    census_headers = [str(name).strip().lower() for name in census_probe.columns]
    census_sample = {
        str(key).strip().lower(): value
        for key, value in census_probe.iloc[0].to_dict().items()
    }
    census_missing = [name for name in CENSUS_REQUIRED if name not in census_headers]
    checks.append(_check(
        'Company Census File exposes the columns the population and features use',
        'missing_census_fields',
        'missing {0}; observed headers {1}; selected member {2}'.format(
            census_missing, census_headers, 'two row probe of the census SODA CSV endpoint'),
        'every column named by the frozen population rule and the declared features is present',
        not census_missing))
    _guard(checks, 'census probe')

    census_select = ','.join([name for name in CENSUS_WANT if name in census_headers])
    census_styles = []
    detected = _date_style(census_sample.get('add_date', ''))
    for style in (detected, 'iso', 'compact', None):
        if style not in census_styles:
            census_styles.append(style)

    cohort = None
    census_state = {}
    census_notes = []
    census_member = ''
    for style in census_styles:
        if cohort is not None:
            break
        where = ''
        if style:
            where = _range_clause(
                'add_date', COHORT_FIRST_DAY,
                COHORT_LAST_DAY + pd.Timedelta(days=1), style)
        for order in (':id', 'dot_number'):
            state = {}
            tag = 'census-{0}-{1}'.format(style or 'plain', order.strip(':'))
            try:
                frame, seen, complete, pages, problems = _stream(
                    CENSUS_ENDPOINT, census_select, where, order, cache, tag,
                    lambda raw, _state=state: _census_page(raw, _state))
            except Exception as exc:
                census_notes.append('{0} raised {1}: {2}'.format(
                    tag, type(exc).__name__, exc))
                continue
            note = '{0} with order {1} saw {2} rows over {3} pages'.format(
                where or 'no date clause', order, seen, pages)
            if problems:
                note = note + ' with problems ' + '; '.join(problems[:3])
            census_notes.append(note)
            if seen > 0 and frame is not None and len(frame) > 0:
                cohort = frame
                census_state = state
                census_state['complete'] = complete
                census_state['pages'] = pages
                census_member = note
                break
    if cohort is None:
        raise AssertionError(
            ('Company Census File produced no usable extract; ' + '; '.join(census_notes))[:4000])

    raw_rows = census_state.get('rows', 0)
    date_rows = census_state.get('date_ok', 0)
    equal_rows = census_state.get('equal_date', 0)
    window_rows = census_state.get('cohort_window', 0)
    carrier_rows = census_state.get('carrier_code', 0)
    unit_rows = census_state.get('has_unit', 0)
    us_rows = census_state.get('us', 0)
    kept_rows = census_state.get('kept', 0)
    revoked_rows = census_state.get('revoked', 0)
    non_us = census_state.get('non_us', {})

    checks.append(_check('Company Census File returned rows', 'census_raw_row_count',
        raw_rows, 'more than zero rows in the pruned ADD_DATE slice', raw_rows > 0))
    parse_floor = int(0.99 * raw_rows)
    checks.append(_check('ADD_DATE values parse into calendar dates',
        'add_date_parseable_rows',
        '{0} of {1} downloaded rows parsed'.format(date_rows, raw_rows),
        'at least 99 percent of downloaded rows carry a parseable ADD_DATE, since the request restricts ADD_DATE to the cohort window',
        raw_rows > 0 and date_rows >= max(1, parse_floor)))
    checks.append(_check('Initial MCS-150 date equals the census ADD_DATE',
        'mcs150_equals_add_date_rows', '{0} of {1}'.format(equal_rows, raw_rows),
        'more than zero rows where the first calendar date of MCS150_DATE equals ADD_DATE',
        equal_rows > 0))
    checks.append(_check('ADD_DATE falls inside the 2020 to 2023 cohort window',
        'cohort_window_rows', '{0} of {1}'.format(window_rows, raw_rows),
        'more than zero rows added between 2020-01-01 and 2023-12-31', window_rows > 0))
    checks.append(_check('Operation code contains the carrier letter',
        'carrier_code_rows', '{0} of {1}'.format(carrier_rows, raw_rows),
        'more than zero rows whose operation code contains the letter C', carrier_rows > 0))
    checks.append(_check('Reported power units are at least one',
        'reported_power_unit_rows', '{0} of {1}'.format(unit_rows, raw_rows),
        'more than zero rows reporting one or more power units', unit_rows > 0))
    checks.append(_check('Physical country is the United States',
        'united_states_rows',
        '{0} of {1}; other country codes observed {2}'.format(us_rows, raw_rows, non_us),
        'more than zero rows whose physical country code is US', us_rows > 0))
    checks.append(_check('Prior revocation flag is counted and excluded',
        'prior_revocation_excluded_rows',
        '{0} rows dropped for the excluded code with {1} rows retained'.format(
            revoked_rows, kept_rows),
        'the excluded revocation code is counted and dropped, and the download is not aborted because it exists elsewhere',
        kept_rows > 0 and 0 <= revoked_rows <= us_rows))
    checks.append(_check('Census extract completed its pagination',
        'census_pagination_complete',
        '{0} pages read, complete flag {1}'.format(
            census_state.get('pages', 0), census_state.get('complete')),
        'the last census page returned fewer rows than the page size before the page cap',
        bool(census_state.get('complete'))))
    _guard(checks, 'Company Census File extract')

    cohort = cohort.dropna(subset=['add_dt'])
    cohort = cohort.sort_values(['add_key', 'dot_number'], kind='mergesort').reset_index(drop=True)
    duplicate_records = int(cohort['dot_number'].duplicated().sum())
    cohort = cohort.drop_duplicates(subset=['dot_number'], keep='first').reset_index(drop=True)
    checks.append(_check('Constructed cohort carries one row per USDOT number',
        'distinct_dot_numbers',
        '{0} rows and {1} distinct USDOT numbers after collapsing {2} duplicate records'.format(
            len(cohort), cohort['dot_number'].nunique(), duplicate_records),
        'one row per USDOT number in the constructed cohort',
        len(cohort) > 0 and cohort['dot_number'].nunique() == len(cohort)))
    _guard(checks, 'constructed census cohort')

    required_min = cohort['add_dt'].min() - pd.Timedelta(days=PRIOR_DAYS)
    required_max = cohort['add_dt'].max() + pd.Timedelta(days=HORIZON_DAYS)

    crash_probe_notes = []
    crash_probe = _probe(CRASH_ENDPOINT, cache, 'crash', crash_probe_notes)
    if crash_probe is None:
        raise AssertionError(
            ('Crash File probe failed; ' + '; '.join(crash_probe_notes))[:4000])
    crash_headers = [str(name).strip().lower() for name in crash_probe.columns]
    crash_sample = {
        str(key).strip().lower(): value
        for key, value in crash_probe.iloc[0].to_dict().items()
    }
    crash_missing = [name for name in CRASH_REQUIRED if name not in crash_headers]
    checks.append(_check(
        'Crash File exposes the columns the label rule uses',
        'missing_crash_fields',
        'missing {0}; observed headers {1}; selected member {2}'.format(
            crash_missing, crash_headers, 'two row probe of the crash SODA CSV endpoint'),
        'dot_number, report_date and federal_recordable are all present',
        not crash_missing))
    _guard(checks, 'crash probe')

    crash_select = ','.join([name for name in CRASH_WANT if name in crash_headers])
    crash_styles = []
    detected = _date_style(crash_sample.get('report_date', ''))
    for style in (detected, 'iso', 'compact', None):
        if style not in crash_styles:
            crash_styles.append(style)

    wanted = set(cohort['dot_number'].tolist())
    crash = None
    crash_state = {}
    crash_notes = []
    crash_member = ''
    for style in crash_styles:
        if crash is not None:
            break
        where = ''
        if style:
            where = _range_clause(
                'report_date', required_min, required_max + pd.Timedelta(days=1), style)
        for order in (':id', 'dot_number'):
            state = {}
            tag = 'crash-{0}-{1}'.format(style or 'plain', order.strip(':'))
            try:
                frame, seen, complete, pages, problems = _stream(
                    CRASH_ENDPOINT, crash_select, where, order, cache, tag,
                    lambda raw, _state=state: _crash_page(raw, _state, wanted))
            except Exception as exc:
                crash_notes.append('{0} raised {1}: {2}'.format(
                    tag, type(exc).__name__, exc))
                continue
            note = '{0} with order {1} saw {2} rows over {3} pages'.format(
                where or 'no date clause', order, seen, pages)
            if problems:
                note = note + ' with problems ' + '; '.join(problems[:3])
            crash_notes.append(note)
            if seen > 0:
                crash = frame if frame is not None else pd.DataFrame(
                    columns=['dot_number', 'report_key', 'recordable'])
                crash_state = state
                crash_state['complete'] = complete
                crash_state['pages'] = pages
                crash_member = note
                break
    if crash is None:
        raise AssertionError(
            ('Crash File produced no usable extract; ' + '; '.join(crash_notes))[:4000])

    first_dt = crash_state.get('min_dt')
    last_dt = crash_state.get('max_dt')
    checks.append(_check('Crash extract covers every prior and outcome window',
        'report_date_coverage',
        'earliest report date {0} and latest report date {1}; clause used {2}'.format(
            first_dt, last_dt, crash_member),
        'earliest report date at or before {0} and latest report date at or after {1}'.format(
            required_min.strftime('%Y-%m-%d'), required_max.strftime('%Y-%m-%d')),
        first_dt is not None and last_dt is not None
        and first_dt <= required_min and last_dt >= required_max))
    checks.append(_check('Crash extract completed its pagination',
        'crash_pagination_complete',
        '{0} pages read, complete flag {1}'.format(
            crash_state.get('pages', 0), crash_state.get('complete')),
        'the last crash page returned fewer rows than the page size before the page cap',
        bool(crash_state.get('complete'))))
    _guard(checks, 'Crash File extract')

    crash = crash.drop_duplicates(
        subset=['dot_number', 'report_key', 'recordable']).reset_index(drop=True)
    crash['report_dt'] = pd.to_datetime(
        crash['report_key'], format='%Y%m%d', errors='coerce')
    crash = crash[crash['report_dt'].notna()].reset_index(drop=True)
    joined = crash.merge(cohort[['dot_number', 'add_dt']], on='dot_number', how='inner')
    joined['lag_days'] = (joined['report_dt'] - joined['add_dt']).dt.days
    checks.append(_check('Crash File rows join to cohort USDOT numbers',
        'matched_crash_rows',
        '{0} crash rows matched {1} cohort carriers'.format(
            len(joined), joined['dot_number'].nunique()),
        'more than zero crash rows matched to cohort carriers', len(joined) > 0))
    _guard(checks, 'crash to census join')

    prior = joined[(joined['lag_days'] >= -PRIOR_DAYS) & (joined['lag_days'] <= 0)]
    window = joined[(joined['lag_days'] > 0) & (joined['lag_days'] <= HORIZON_DAYS)]
    positive_rows = window[window['recordable'].eq('Y')]
    prior_dots = set(prior['dot_number'].unique())
    label_dots = set(positive_rows['dot_number'].unique())

    minimum_lag = int(positive_rows['lag_days'].min()) if len(positive_rows) else None
    maximum_lag = int(positive_rows['lag_days'].max()) if len(positive_rows) else None
    checks.append(_check('Positive labels fall strictly inside the 730 day outcome window',
        'label_lag_days',
        'minimum lag {0} days and maximum lag {1} days over {2} positive crash rows'.format(
            minimum_lag, maximum_lag, len(positive_rows)),
        'minimum lag of at least 1 day and maximum lag of at most 730 days',
        minimum_lag is not None and maximum_lag is not None
        and minimum_lag >= 1 and maximum_lag <= HORIZON_DAYS))

    recordable_counts = {str(key): int(value) for key, value in
                         window['recordable'].value_counts().items()}
    unexpected = [key for key in recordable_counts if key not in ('Y', 'N', '')]
    checks.append(_check('In-window crash rows carry a usable recordable flag',
        'federal_recordable_values', 'counts {0}'.format(recordable_counts),
        'only Y, N or blank values among crash rows inside cohort outcome windows',
        not unexpected))

    checks.append(_check('Prior crash history is read only at or before the decision date',
        'carriers_with_prior_crash',
        '{0} carriers excluded for a crash dated within 730 days at or before ADD_DATE'.format(
            len(prior_dots)),
        'prior window rows are dated at or before ADD_DATE and never inside the scored outcome window',
        bool((prior['lag_days'] <= 0).all()) if len(prior) else True))
    _guard(checks, 'crash history')

    cohort = cohort[~cohort['dot_number'].isin(prior_dots)].reset_index(drop=True)
    cohort[TARGET] = cohort['dot_number'].isin(label_dots).astype('int64')
    checks.append(_check('Constructed cohort carries positive labels',
        'positive_carriers', int(cohort[TARGET].sum()),
        'more than zero carriers with a recordable crash in the outcome window',
        int(cohort[TARGET].sum()) > 0))
    _guard(checks, 'constructed labels')

    in_split = (
        (cohort['add_dt'] < TRAIN_END)
        | ((cohort['add_dt'] >= EVAL_START) & (cohort['add_dt'] < EVAL_END))
        | ((cohort['add_dt'] >= HOLDOUT_START) & (cohort['add_dt'] < HOLDOUT_END))
    )
    embargo_rows = int((~in_split).sum())
    train = cohort[cohort['add_dt'] < TRAIN_END]
    eval_part = cohort[(cohort['add_dt'] >= EVAL_START) & (cohort['add_dt'] < EVAL_END)]
    holdout = cohort[(cohort['add_dt'] >= HOLDOUT_START) & (cohort['add_dt'] < HOLDOUT_END)]

    checks.append(_check('Embargo cohorts are excluded from the shipped splits',
        'embargo_rows_excluded', embargo_rows,
        'every cohort row falls in one split or in a 30 day embargo window',
        embargo_rows >= 0
        and len(train) + len(eval_part) + len(holdout) + embargo_rows == len(cohort)))
    _guard(checks, 'split assignment')

    train_out = _output_frame(train)
    eval_out = _output_frame(eval_part)
    holdout_out = _output_frame(holdout)
    combined = pd.concat([train_out, eval_out, holdout_out], ignore_index=True)

    for label, frame in (('train', train_out), ('eval', eval_out), ('holdout', holdout_out)):
        positives = int(frame[TARGET].sum())
        checks.append(_check('Split carries both target classes', '{0}_rows'.format(label),
            '{0} rows with {1} positives'.format(len(frame), positives),
            'more than zero rows, at least one positive and at least one non-positive',
            len(frame) > 0 and 0 < positives < len(frame)))

    id_sets = {
        'train': set(train_out['dot_number']),
        'eval': set(eval_out['dot_number']),
        'holdout': set(holdout_out['dot_number']),
    }
    overlaps = []
    for first, second in (('train', 'eval'), ('train', 'holdout'), ('eval', 'holdout')):
        shared = id_sets[first] & id_sets[second]
        if shared:
            overlaps.append((first, second, len(shared)))
    checks.append(_check('Splits share no USDOT number', 'split_id_overlap',
        'overlaps {0}'.format(overlaps),
        'no USDOT number appears in more than one split', not overlaps))

    frames = (train_out, eval_out, holdout_out)
    checks.append(_check('Every split exposes the identical declared column list',
        'shipped_columns',
        'column lists {0}'.format([list(frame.columns) for frame in frames]),
        'identical columns across splits, ordered as identifier, time, features, target',
        all(list(frame.columns) == OUTPUT_COLUMNS for frame in frames)))
    checks.append(_check('Target column is binary', 'target_values',
        'values {0}'.format(sorted({int(value) for value in combined[TARGET].tolist()})),
        'only 0 and 1 in the target column',
        set(int(value) for value in combined[TARGET].tolist()) <= {0, 1}))
    checks.append(_check('Shipped rows are ordered by time then identifier',
        'split_row_order',
        'monotonic time column per split',
        'ADD_DATE is non-decreasing inside every split after the deterministic sort',
        all(bool(frame['add_date'].is_monotonic_increasing) for frame in frames)))

    unparseable = {}
    for name in COUNT_FEATURES:
        text = cohort[name].fillna('').astype(str).str.strip()
        numbers = pd.to_numeric(text, errors='coerce')
        bad = text[(text != '') & numbers.isna()]
        unparseable[name] = [str(item) for item in bad.head(5).tolist()]

    for name in FEATURE_COLUMNS:
        if name in COUNT_FEATURES:
            present = int(combined[name].notna().sum())
            bad = unparseable.get(name, [])
            observed = '{0} non-missing values across {1} shipped rows with {2} unparseable count values in the constructed cohort'.format(
                present, len(combined), len(bad) if bad else 0)
            if bad:
                observed = observed + '; examples {0}'.format(bad)
            passed = present > 0 and not bad
        else:
            text = combined[name].fillna('').astype(str).str.strip()
            present = int((text != '').sum())
            observed = '{0} non-missing text values across {1} shipped rows'.format(
                present, len(combined))
            passed = present > 0
        checks.append(_check('Declared feature column carries values', name, observed,
            'at least one non-missing value for the shipped feature and no unparseable count value',
            passed))

    shipped = set(OUTPUT_COLUMNS)
    checks.append(_check('Shipped columns exclude crash fields and current status',
        'shipped_column_families', '{0}'.format(OUTPUT_COLUMNS),
        'no Crash File field and no current vintage status field among shipped columns',
        shipped.isdisjoint({'report_date', 'federal_recordable', 'status_code'})))

    last_window_end = COHORT_LAST_DAY + pd.Timedelta(days=HORIZON_DAYS)
    checks.append(_check('Outcome horizon in days equals the declared 24 months',
        'label_window_days',
        '{0} days; last cohort day plus horizon is {1}'.format(
            HORIZON_DAYS, last_window_end.strftime('%Y-%m-%d')),
        '730 days, closing on or before 2025-12-31 for every cohort day',
        HORIZON_DAYS == 730 and last_window_end <= pd.Timestamp('2025-12-31'),
        kind='unit'))
    power_values = pd.to_numeric(combined['power_units'], errors='coerce').dropna()
    checks.append(_check('Power units are a whole vehicle count on the shipped rows',
        'power_units_frame',
        'minimum {0} and maximum {1} over {2} non-missing values'.format(
            int(power_values.min()) if len(power_values) else None,
            int(power_values.max()) if len(power_values) else None,
            len(power_values)),
        'whole numbers of vehicles with a minimum of at least one after the population filter',
        len(power_values) > 0 and int(power_values.min()) >= 1
        and bool(((power_values % 1) == 0).all()),
        kind='unit'))

    _guard(checks, 'constructed splits')

    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)
    train_out.to_csv(output / 'public' / 'train.csv', index=False)
    eval_out.to_csv(output / 'public' / 'eval.csv', index=False)
    holdout_out.to_csv(output / 'private' / 'holdout.csv', index=False)
    return checks
