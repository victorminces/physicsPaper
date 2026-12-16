"""Recover deidentified classroom membership from previously matched workbooks."""
from collections import Counter
import re
import unicodedata

import numpy as np
import pandas as pd


ITEMS_IN_SOURCE_ORDER = ('school_liking', 'science_enjoyment', 'physics_enjoyment',
                         'science_career', 'physics_career', 'learning', 'attention', 'excitement')


def class_labels(frame):
    columns = [c for c in frame if str(c).strip().casefold() in
               {'your science class period', 'your science class homeroom'}]
    if len(columns) != 1:
        raise ValueError('Expected exactly one period/homeroom field per wave.')
    labels = frame[columns[0]].fillna('').astype(str).str.strip().str.casefold()
    return labels.str.replace(r'^([0-9]+)\.0+$', r'\1', regex=True)


def class_membership(pre, post):
    """Normalize annotations only when the number is present in the other wave."""
    pre, post = pre.copy(), post.copy()
    for wave, opposite in [(pre, post), (post, pre)]:
        known = set(opposite)
        for raw in set(wave):
            match = re.fullmatch(r'(\d+)\s*\(.*period.*\)', raw)
            if match and match[1] in known:
                wave.loc[wave == raw] = match[1]
    agreement = pre.ne('') & pre.eq(post)
    corroborated = set(pre[agreement])
    return pre, post, agreement, pre.isin(corroborated), post.isin(corroborated)


def matched_name_keys(frame):
    keys = frame.iloc[:, 1:3].fillna('').astype(str).apply(lambda x: x.str.strip().str.casefold())
    return list(keys.itertuples(index=False, name=None))


def normalized_header(value):
    return ' '.join(unicodedata.normalize('NFKC', str(value)).split()).casefold().rstrip('.')


def reconstruct(source, baseline, codebook):
    """Verify response vectors and nesting without linking to public IDs.

    The public release randomized IDs. Compare complete paired response-vector
    multisets within teacher, then compare the multiset of whole teacher blocks.
    No individual record is matched by score and no name/key is exported.
    """
    files = sorted(source.glob('*/surveyMatched.xlsx'))
    order = codebook.item_id.tolist()
    positions = [ITEMS_IN_SOURCE_ORDER.index(item) for item in order]
    wording = codebook.set_index('item_id')
    pairs, source_signatures, cluster_rows = [], [], []
    gender_codes, wording_variants = Counter(), Counter()
    for k, path in enumerate(files, 1):
        with pd.ExcelFile(path) as book:
            pre = pd.read_excel(book, 'PreSurveyNumeric')
            post = pd.read_excel(book, 'PostSurveyNumeric')
            unmatched_pre = len(pd.read_excel(book, 'PreNotPost'))
            unmatched_post = len(pd.read_excel(book, 'PostNotPre'))
        names = matched_name_keys(pre)
        if names != matched_name_keys(post) or any(not a or not b for a, b in names):
            raise ValueError(f'Paired name/row alignment failed in workbook {k}.')
        duplicated = set(key for key, count in Counter(names).items() if count > 1)
        a = pre.iloc[:, 5:13].apply(pd.to_numeric).to_numpy()[:, positions]
        b = post.iloc[:, 4:12].apply(pd.to_numeric).to_numpy()[:, positions]
        if not np.isin(a, range(-3, 4)).all() or not np.isin(b, range(-3, 4)).all():
            raise ValueError(f'Missing or invalid 7-point responses in workbook {k}.')
        matrix = np.column_stack((a, b)).astype(int)
        source_signatures.append(tuple(sorted(map(tuple, matrix))))
        for q, item in enumerate(order):
            for wave, frame, offset in [('pre', pre, 5), ('post', post, 4)]:
                ref = wording.loc[item, wave + '_question']
                actual = str(frame.columns[offset + positions[q]])
                relation = ('exact' if actual == ref else 'normalized_match'
                            if normalized_header(actual) == normalized_header(ref) else 'other_variant')
                wording_variants[item, wave, relation] += 1
        raw_pre, raw_post = class_labels(pre), class_labels(post)
        p, s, agreement, eligible_pre, eligible_post = class_membership(raw_pre, raw_post)
        # Use independent labels for each requested scenario. Unknowns stay null.
        levels = {label: f'C{i:02d}' for i, label in enumerate(sorted(set(p[agreement])), 1)}
        teacher = f'R{k:02d}'
        cluster_rows.append(dict(teacher=teacher, matched=len(pre), pre_only=unmatched_pre,
                                 post_only=unmatched_post, raw_pre_levels=raw_pre.replace('', np.nan).nunique(),
                                 normalized_agreements=int(agreement.sum()), corroborated_classes=len(levels),
                                 usable_pre=int(eligible_pre.sum()), usable_post=int(eligible_post.sum()),
                                 duplicate_name_rows=sum(key in duplicated for key in names)))
        cols = [c for c in pre if str(c).strip().casefold() == 'what is your gender?']
        if len(cols) == 1:
            codes = pre[cols[0]].fillna('').astype(str).str.strip().str.casefold()
            # Retain common exact responses as aggregates. Free text is never exported.
            categories = {'female': 'female', 'male': 'male', 'prefer not to say': 'prefer_not_to_say',
                          'non-binary': 'nonbinary', 'nonbinary': 'nonbinary', '': 'blank'}
            gender_codes.update(categories.get(code, 'other_unclassified') for code in codes)
        else:
            gender_codes['field_absent'] += len(pre)
        for i, values in enumerate(matrix):
            memberships = (levels.get(p.iat[i]) if agreement.iat[i] else None,
                           levels.get(p.iat[i]) if eligible_pre.iat[i] else None,
                           levels.get(s.iat[i]) if eligible_post.iat[i] else None)
            for q, item in enumerate(order):
                pairs.append((teacher, f'S{i + 1:03d}', item, *memberships,
                              values[q], values[q + len(order)], names[i] in duplicated))
    wide_public = baseline.pivot(index=['teacher_id', 'student_id'], columns='item_id', values=['pre', 'post'])
    cols = [(wave, item) for wave in ['pre', 'post'] for item in order]
    public_signatures = [tuple(sorted(map(tuple, t[cols].to_numpy())))
                         for _, t in wide_public.groupby(level=0)]
    if Counter(public_signatures) != Counter(source_signatures):
        raise ValueError('Recovered paired response vectors do not reproduce the full public baseline blocks.')
    records = pd.DataFrame(pairs, columns=['teacher_id', 'student_id', 'item_id', 'strict_class',
                                          'pre_class', 'post_class', 'pre', 'post', 'ambiguous_name'])
    records['change'] = records.post - records.pre
    variants = pd.DataFrame([(*k, n) for k, n in sorted(wording_variants.items())],
                            columns=['item_id', 'wave', 'relation_to_codebook', 'workbooks'])
    return records, pd.DataFrame(cluster_rows), gender_codes, variants
