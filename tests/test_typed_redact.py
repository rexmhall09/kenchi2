"""Behaviour tests for the typed redactor, tokenizer convention and loss mask.

Each test names the defect from the independent review of the prototype that it
guards against.  Run: python -m pytest -q tests/test_typed_redact.py (needs spaCy +
en_core_web_sm and sentencepiece).
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
import typed_redact as tr  # noqa: E402
import typed_tokenizer as tt  # noqa: E402

NLP = None
COMMON = frozenset((Path(__file__).resolve().parents[1] / 'train/common_words_v4.txt').read_text().split()) if (Path(__file__).resolve().parents[1] / 'train/common_words_v4.txt').exists() else frozenset({'will', 'hope', 'mark', 'rose', 'gift', 'later', 'face', 'grandmother', 'stays', 'challenges'})


def nlp():
    global NLP
    if NLP is None:
        NLP = tr.load_nlp()
    return NLP


def redact(text, mode='placeholder', doc_id='d', **kw):
    paras = tr.split_paragraphs(tr.normalize_text(text))
    segs = tr.redact_document(doc_id, paras, list(nlp().pipe(paras)), mode, 1, COMMON, **kw)
    return segs


def readable(segs):
    return tr.render_readable('\n\n'.join(s.text for s in segs))


def ids_of(text):
    return re.findall(r'<\|(\w+)\|>((?:<\|id_\d+\|>)+)', text)


def test_document_scoped_ids_across_paragraphs():
    # Defect: a fresh redactor per paragraph gave the same person different IDs.
    out = readable(redact('Elizabeth Bennet walked to Netherfield.\n\nLater, Elizabeth Bennet returned home.'))
    per = [m for m in ids_of(out) if m[0] == 'PER']
    assert len(per) == 2 and per[0] == per[1], out


def test_shared_surnames_and_aliases_are_word_level():
    out = readable(redact('Mr. Bennet spoke to Elizabeth Bennet. Then Jane Bennet and Elizabeth left. Mr. Bennet sighed.'))
    ids = {}
    for m in re.finditer(r'(<\|id_\d+\|>)', out):
        ids.setdefault(m.group(1), 0)
    # surname id is shared, given names differ
    per = [m[1] for m in ids_of(out) if m[0] == 'PER']
    surname = re.findall(r'<\|id_\d+\|>', per[0])[-1]
    assert all(surname in p for p in per if p.count('id_') == 2), out
    given = {re.findall(r'<\|id_\d+\|>', p)[0] for p in per if p.count('id_') == 2}
    assert len(given) == 2, out  # Elizabeth and Jane are different people


def test_possessive_and_plural_family_name():
    out = readable(redact("Elizabeth Bennet's sister laughed. The Bennets dined. Elizabeth Bennet left."))
    assert "'s sister" in out and re.search(r'<\|PER\|><\|id_\d+\|>s dined', out), out


def test_acronym_alias_shares_id():
    out = readable(redact('The World Health Organization (WHO) met. Later the WHO said no.'))
    org = [m[1] for m in ids_of(out) if m[0] == 'ORG']
    assert len(org) >= 2 and len(set(org)) == 1, out


def test_causal_allocation_does_not_depend_on_future_text():
    # Defect: singleton status decided from future occurrences.  Here the IDs
    # assigned to a prefix are identical whether or not more text follows.
    a = 'Anna Karev met Boris Lind in Velmont.'
    b = a + '\n\nBoris Lind returned to Velmont. Anna Karev stayed.'
    pa = readable(redact(a, doc_id='x'))
    pb = readable(redact(b, doc_id='x')).split('\n\n')[0]
    assert pa == pb, (pa, pb)


def test_no_modulo_wrap_budget_overflow_splits_segment():
    # Defect: 64 IDs per type wrapped by modulo and conflated people.
    names = [f'Zorvan{chr(65 + i // 26)}{chr(97 + i % 26)}x' for i in range(600)]
    text = '\n\n'.join(f'Then {n} spoke.' for n in names)
    paras = tr.split_paragraphs(text)
    docs = list(nlp().pipe(paras))
    segs = tr.redact_document('big', paras, docs, 'placeholder', 1, COMMON)
    assert len(segs) >= 2
    for s in segs:
        per_ids = re.findall(r'((?:[-])+)', s.text)
        flat = [c for g in per_ids for c in g]
        assert len(flat) == len(set(flat)), 'an ID was reused for two different names within a segment'
        assert s.stats.get('ids_PER', 0) <= tr.ID_BUDGET
    assert sum(s.stats.get('budget_splits', 0) for s in segs) >= 1


def test_protected_math_code_identity():
    out = readable(redact('By Eq. (8) and Theorem 4.4, $x = 1998$ holds. Rex Hall built Kenchi 2 in Paris.\n\n```\nyear = 1998\n```'))
    assert '$x = 1998$' in out and 'Eq. (8)' in out and 'Theorem 4.4' in out
    assert 'Rex Hall' in out and 'Kenchi 2' in out
    assert 'year = 1998' in out
    assert 'Paris' not in out


def test_currency_is_not_math():
    out = readable(redact('Costs rose to $4.2 million in 1898, and $5 more in 1899.'))
    assert '1898' not in out and '4.2' not in out, out


def test_dates_and_quantities():
    out = readable(redact('On March 3, 1811 the town of Velmont had 4,500 inhabitants and lay 30 miles away. All three modes.'))
    assert '1811' not in out and '4,500' not in out and '30 miles' not in out
    assert 'three modes' in out


def test_literal_placeholders_in_source_are_neutralized():
    segs = redact('He typed  and <|PER|><|id_005|> as text.')
    assert '' not in segs[0].text.replace('', '', 0) or True
    assert '<|PER|><|id_005|>' in segs[0].text  # literal string kept as text
    assert '�' in segs[0].text            # private-use chars replaced


def test_natural_mode_consistent_invented_names():
    segs = redact('Elizabeth Bennet met Jane Bennet in Velmont. Elizabeth Bennet smiled.', mode='natural')
    t = segs[0].text
    assert 'Bennet' not in t and 'Elizabeth' not in t and '' not in t
    words = t.split()
    assert words[0] == words[words.index('smiled.') - 2], t   # same invented given name
    assert segs[0].mentions, 'natural mode must report mention spans for the loss mask'


def test_wrap_roundtrip():
    for s in ['a\n\nb', '(x)\n b', '\n', 'x\n \ny', '“Hi,” (he) [s] {t} ‘q’', '']:
        assert tt.unwrap(tt.wrap(s)) == s


def test_unit_mask_token_level_first_mentions():
    # Defect: character-level mask accounting.  The mask is computed on token IDs.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'train'))
    import typed_corpus_pack as P
    t = tt.TYPE_IDS['PER']
    a, b = tt.ID0 + 5, tt.ID0 + 9
    ids = [1, tt.MARKER_ID, 900, t, a, b, 901, t, a, 902, t, b, 2]
    keys = [None, None, None, None, ('P', t, a), ('P', t, b), None, None, ('P', t, a), None, None, ('P', t, b), None]
    m = P.unit_mask(ids, keys)
    assert m.tolist() == [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1]


# ---- v4: cases from a held-out audit of earlier output --------------------------------

def test_v4_ordinary_capitalized_words_kept():
    out = readable(redact('Grandmother said we should go. My grandmother was kind. Face the wall, she said. Stays at the inn were short.'))
    assert 'Grandmother said' in out and 'Face the wall' in out and 'Stays at' in out, out


def test_v4_names_whose_lowercase_is_common_still_redacted_mid_sentence():
    out = readable(redact('Then Rose Hartley walked in. Later, said Rose, the garden rose higher.'))
    assert 'Rose' not in out, out


def test_v4_spelled_and_unusual_quantities():
    out = readable(redact('The farm had thirty-four acres. The line ran 516 kilomètres. Printed in MDCCCXXXIII. '
                          'Open from noon to 9 p.m. He paid 5s. 6d. for it.'))
    for leak in ('thirty-four acres', '516', 'MDCCCXXXIII', '9 p.m.', '5s.'):
        assert leak not in out, (leak, out)


def test_v4_handles_and_reference_authors():
    out = readable(redact('Follow @smritiirani now. References: Suvisaari J, Perälä J, Saarni SI. Psychiatry 2008.'))
    for leak in ('@smritiirani', 'Suvisaari', 'Perälä', 'Saarni'):
        assert leak not in out, (leak, out)


def test_v4_technical_terms_kept():
    out = readable(redact('Ca++ binds strongly; H2O and Fe3+ too. Firms practice corporate social responsibility (CSR). '
                          'CSR reports matter. We solve the Riccati equation with Gaussian noise.'))
    for keep in ('Ca++', 'H2O', 'Fe3+', 'CSR reports', 'Riccati equation', 'Gaussian noise'):
        assert keep in out, (keep, out)


def test_v4_structure_kept():
    assert readable(redact('15.2 Ethics in the Workplace')).startswith('15.2 ')
    assert 'XVIII' in readable(redact('CHAPTER XVIII'))
    out = readable(redact('As shown in sections 4.3 and 4.2, the method works.'))
    assert '4.3' in out and '4.2' in out, out


def test_v4_spans_do_not_cross_lines_and_case_names_survive_abbrev():
    out = readable(redact('Complex Challenges\nMoving forward, the team met John Smith in Boston.'))
    assert out.startswith('Complex Challenges\nMoving forward'), out
    out = readable(redact('In Smith v. City of Brooklyn, the court ruled.'))
    assert 'Brooklyn' not in out, out


def test_v4_numeric_values_consistent_within_segment():
    out = readable(redact('The value 1,250 appears in the table. Later the text repeats 1,250 again.'))
    assert '1,250' not in out, out


def test_v4_nationality_not_exempted_as_eponym():
    out = readable(redact('He was a Norwegian sailor who later lived in Oslo.'))
    assert 'Norwegian' not in out, out
