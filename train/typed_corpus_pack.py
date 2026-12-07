"""Dedup, fit the tokenizer, and pack the typed-redacted corpus for the trainer.

Subcommands::

    python typed_corpus_pack.py dedup     --corpus C
    python typed_corpus_pack.py tokenizer --corpus C --out TOKDIR [--sample-chars 2.5e8]
    python typed_corpus_pack.py pack      --corpus C --tokenizer TOKDIR/tokenizer.model --out OUT
    python typed_corpus_pack.py verify    --dir OUT/train-2048 --tokenizer ...

Output format (one directory per stage, e.g. ``train-2048``, ``long-8192``,
``long-16384``, ``long-32768``, ``heldout-2048``):

* ``train.scrambled.u16``: little-endian uint16, ``rows x width``.  Each row holds
  whole units ``[BOS, (<|redacted|>), tokens..., EOS]`` back to back, right-padded
  with PAD (3).  A unit is a contiguous run of paragraphs from one namespace segment.
* ``train.lossmask.u8``: ``np.packbits(mask.reshape(-1), bitorder='little')`` over the
  same positions.  Bit 1: the token at this position may be a prediction target.
  Bit 0 at: PAD, BOS, the ``<|redacted|>`` marker, and every *first mention inside the
  unit* of a placeholder ID (or, in natural mode, of an invented name/value).  Repeat
  mentions, type tokens and EOS are targets.
* ``units.jsonl``: provenance per unit (segment, document, source, licence, split,
  row, offset, length, counts).  ``metrics.json``: counts and a ``sha256`` map.

Long stages draw on a hash-selected reserve of segments that is disjoint from the
2,048-token stage, so no text is seen twice.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    from train import typed_redact as tr
    from train import typed_tokenizer as tt
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import typed_redact as tr
    import typed_tokenizer as tt

SEED = 20261201
LONG_WIDTHS = (8192, 16384, 32768)
LONG_FRACTION = 0.08          # share of eligible segments reserved for long-context stages
LONG_SPLIT = (0.4, 0.3, 0.3)  # of reserved segments: 8K / 16K / 32K
LONG_MIN_TOKENS = 3000
BOS, EOS, PAD = 1, 2, 3


def _h(*parts) -> int:
    return int.from_bytes(hashlib.sha256('\0'.join(map(str, parts)).encode()).digest()[:8], 'big')


def done_shards(corpus: Path) -> list[str]:
    return sorted(f'{p.parent.name}/{p.name[:-len(".jsonl.done")]}' for p in (corpus / 'segments').glob('*/*.jsonl.done'))


def iter_segments(corpus: Path, shards=None):
    import zstandard as zstd
    shards = shards if shards is not None else done_shards(corpus)
    for sh in shards:
        f = corpus / 'segments' / f'{sh}.jsonl.zst'
        with open(f, 'rb') as raw:
            r = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(raw), encoding='utf-8')
            for line in r:
                yield line


# ---------------------------------------------------------------------------------------
# Near-duplicate removal
# ---------------------------------------------------------------------------------------

def dedup(corpus: Path):
    """Near-duplicate removal over all finished shards.  Incremental: documents seen by
    an earlier run keep their earlier decision and are matched against first."""
    prior_path = corpus / 'dedup.json'
    prior = json.loads(prior_path.read_text()) if prior_path.exists() else {'drop': {}, 'seen': []}
    prior_seen = set(prior.get('seen', []))
    docs = []
    for sh in done_shards(corpus):
        for line in (corpus / 'fingerprints' / f'{sh}.jsonl').open():
            docs.append(json.loads(line))
    # earlier runs first; then held-out documents, so a train edition of a held-out work
    # is the one dropped
    docs.sort(key=lambda d: (d['doc'] not in prior_seen, d['split'] != 'heldout', d['doc']))
    df = Counter(a for d in docs for a in d['anchors'])
    post = defaultdict(list)
    seen_sha = {}
    drop = {}
    for i, d in enumerate(docs):
        if d['doc'] in prior_seen:
            if d['doc'] in prior['drop']:
                drop[d['doc']] = prior['drop'][d['doc']]
                continue
            seen_sha[d['sha256']] = d['doc']
            for a in d['anchors']:
                if df[a] <= 200:
                    post[a].append(i)
            continue
        if d['sha256'] in seen_sha:
            drop[d['doc']] = ('exact', seen_sha[d['sha256']])
            continue
        anchors = [a for a in d['anchors'] if df[a] <= 200]
        hits = Counter()
        for a in anchors:
            for j in post[a]:
                hits[j] += 1
        dup_of = None
        for j, c in hits.most_common(3):
            o = docs[j]
            denom = min(len(anchors), len([a for a in o['anchors'] if df[a] <= 200]))
            if denom >= 10 and c >= 0.5 * denom:
                dup_of = o['doc']
                break
        if dup_of:
            drop[d['doc']] = ('near', dup_of)
            continue
        seen_sha[d['sha256']] = d['doc']
        for a in anchors:
            post[a].append(i)
    by_split = Counter((d['split'], d['doc'] in drop) for d in docs)
    chars = Counter((d['doc'] in drop) for d in docs for _ in [0])
    dropped_chars = sum(d['chars'] for d in docs if d['doc'] in drop)
    rep = {'documents': len(docs), 'dropped': len(drop), 'dropped_chars': dropped_chars,
           'kept_chars': sum(d['chars'] for d in docs) - dropped_chars,
           'exact': sum(v[0] == 'exact' for v in drop.values()),
           'near': sum(v[0] == 'near' for v in drop.values()),
           'by_split_dropped': {f'{k[0]}:{"drop" if k[1] else "keep"}': v for k, v in by_split.items()},
           'method': 'winnowed 8-word shingles (hash%32==0, <=400/doc, anchors in >200 docs ignored); '
                     'dup if >=50% of the smaller anchor set is shared; exact SHA-256 of cleaned text'}
    prior_path.write_text(json.dumps({'report': rep, 'drop': drop, 'seen': sorted(d['doc'] for d in docs)}))
    print(json.dumps(rep, indent=1))
    return rep


def load_drop(corpus: Path) -> set:
    return set(json.loads((corpus / 'dedup.json').read_text())['drop'])


# ---------------------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------------------

def fit_sample(corpus: Path, sample_pct: int, drop=frozenset()):
    """Deterministic fit sample: train-split segments whose hash is under sample_pct%."""
    for line in iter_segments(corpus):
        r = json.loads(line)
        if r['split'] != 'train' or r['doc'] in drop or _h('tok', SEED, r['id']) % 100 >= sample_pct:
            continue
        yield from tt.fit_fragments(r['text'])


def export_sample(corpus: Path, out: Path, sample_pct: int):
    import zstandard as zstd
    n = k = 0
    with open(out, 'wb') as raw:
        w = io.TextIOWrapper(zstd.ZstdCompressor(level=6).stream_writer(raw), encoding='utf-8')
        for fr in fit_sample(corpus, sample_pct):
            w.write(json.dumps(fr, ensure_ascii=False) + '\n')
            n += len(fr)
            k += 1
        w.close()
    print(json.dumps({'fragments': k, 'chars': n, 'shards': done_shards(corpus), 'sample_pct': sample_pct}))


def fit_tokenizer(corpus, out: Path, sample_chars: float, threads: int, sample_pct: int = 6, samples=None):
    out.mkdir(parents=True, exist_ok=True)
    frags = []
    n = 0
    if samples:
        import zstandard as zstd
        for f in samples:
            with open(f, 'rb') as raw:
                for line in io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(raw), encoding='utf-8'):
                    frags.append(json.loads(line))
                    n += len(frags[-1])
    else:
        for fr in fit_sample(corpus, sample_pct, load_drop(corpus)):
            frags.append(fr)
            n += len(fr)
            if n >= sample_chars:
                break
    digest = hashlib.sha256('\n'.join(frags).encode()).hexdigest()
    t0 = time.time()
    tt.fit(frags, str(out / 'tokenizer'), threads=threads)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(out / 'tokenizer.model'))
    res = tt.check(sp)
    info = {'fragments': len(frags), 'chars': n, 'samples': [str(p) for p in samples or []], 'fit_input_sha256': digest, 'fit_seconds': time.time() - t0,
            'model_sha256': hashlib.sha256((out / 'tokenizer.model').read_bytes()).hexdigest(),
            'checks': res}
    (out / 'fit.json').write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in info.items() if k != 'checks'}, indent=1))
    print('copy-stability failures:', res['copy_stability_failures'])


# ---------------------------------------------------------------------------------------
# Encoding a segment into units with loss masks
# ---------------------------------------------------------------------------------------
_SP = None


def _init_sp(path):
    global _SP
    import sentencepiece as spm
    _SP = spm.SentencePieceProcessor(model_file=path)


def _wrap_with_map(text: str):
    """tt.wrap(text) plus a map from each text position (and len) to its wrapped position."""
    out = [' ']
    pos = 1
    n = len(text)
    idx = [0] * (n + 1)
    i = 0
    while i < n:
        c = text[i]
        idx[i] = pos
        out.append(c)
        pos += 1
        if c == '\n':
            j = i + 1
            while j < n and text[j] == '\n':
                idx[j] = pos
                out.append('\n')
                pos += 1
                j += 1
            out.append(' ')
            pos += 1
            i = j
            continue
        if c in tt.OPENERS:
            out.append(' ')
            pos += 1
        i += 1
    idx[n] = pos
    w = ''.join(out)
    assert w == tt.wrap(text)
    return w, idx


def encode_paragraph(sp, para: str, mentions):
    """Token IDs and per-token mention keys (None for ordinary tokens).

    Placeholder IDs get key ``('P', type_id, id_id)``; natural-mode mentions get
    ``('N', key)`` on every token of the mention.  The type token itself has no key.
    """
    w, idx = _wrap_with_map(para)
    cuts = []
    for s, e, key in mentions:
        ws, we = idx[s], idx[e]
        if ws > 0 and w[ws - 1] == ' ':
            ws -= 1
        while we < len(w) and not (w[we].isspace() or w[we] in tt.SENT_PUNCT):
            we += 1
        cuts.append((ws, we, key))
    cuts.sort()
    ids, keys = [], []
    pos = 0

    def plain(seg):
        # placeholders inside plain text
        p0 = 0
        last_type = None
        for m in tr.PUA_RE.finditer(seg):
            if m.start() > p0:
                t = sp.encode(seg[p0:m.start()])
                ids.extend(t)
                keys.extend([None] * len(t))
                last_type = None
            pid = tt.placeholder_id(m.group(0))
            ids.append(pid)
            if tt.ID0 <= pid < tt.FIRST_FREE:
                keys.append(('P', last_type, pid))
            else:
                last_type = pid
                keys.append(None)
            p0 = m.end()
        if p0 < len(seg):
            t = sp.encode(seg[p0:])
            ids.extend(t)
            keys.extend([None] * len(t))

    for ws, we, key in cuts:
        if ws < pos:
            continue
        plain(w[pos:ws])
        t = sp.encode(w[ws:we])
        ids.extend(t)
        keys.extend([('N', key)] * len(t))
        pos = we
    plain(w[pos:])
    return ids, keys


def unit_mask(ids, keys):
    """1 = target allowed.  First mention of every key inside the unit is masked."""
    seen = set()
    mask = np.ones(len(ids), dtype=np.uint8)
    for i, (t, k) in enumerate(zip(ids, keys)):
        if t in (BOS, PAD) or t == tt.MARKER_ID:
            mask[i] = 0
        elif k is not None:
            if k[0] == 'P':
                if k in seen:
                    continue
                mask[i] = 0
                # mark seen only after the whole mention (multi-id person names) is done
                seen.add(k)
            else:
                if k in seen and not (i > 0 and keys[i - 1] == k and mask[i - 1] == 0):
                    continue
                mask[i] = 0
                seen.add(k)
    return mask


def _segment_units(r, max_tokens):
    """Split a segment's paragraphs into contiguous units of <= max_tokens payload."""
    sp = _SP
    paras = r['text'].split('\n\n')
    # distribute natural-mode mentions to paragraphs
    starts = []
    p0 = 0
    for p in paras:
        starts.append(p0)
        p0 += len(p) + 2
    per_para = [[] for _ in paras]
    j = 0
    for s, e, key in sorted(r.get('mentions') or []):
        while j + 1 < len(starts) and starts[j + 1] <= s:
            j += 1
        per_para[j].append((s - starts[j], e - starts[j], key))
    encoded = []
    for k, (p, ms) in enumerate(zip(paras, per_para)):
        ids, keys = encode_paragraph(sp, p, ms)
        if k + 1 < len(paras):
            ids = ids + [tt.NEWLINE_ID, tt.NEWLINE_ID]
            keys = keys + [None, None]
        encoded.append((ids, keys))
    units = []
    cur_i, cur_k = [], []
    for ids, keys in encoded:
        while len(ids) > max_tokens:              # very long paragraph: cut at a sentence end
            cut = max_tokens
            for q in range(max_tokens - 1, max_tokens // 2, -1):
                if _SP.id_to_piece(ids[q]) in ('.', '!', '?') and keys[q] is None:
                    cut = q + 1
                    break
            if cur_i:
                units.append((cur_i, cur_k))
                cur_i, cur_k = [], []
            units.append((ids[:cut], keys[:cut]))
            ids, keys = ids[cut:], keys[cut:]
        if cur_i and len(cur_i) + len(ids) > max_tokens:
            units.append((cur_i, cur_k))
            cur_i, cur_k = [], []
        cur_i = cur_i + ids
        cur_k = cur_k + keys
    if cur_i:
        units.append((cur_i, cur_k))
    return units


def process_segment(line):
    r = json.loads(line)
    if r['split'] == 'heldout':
        stage = 'heldout-2048'
    else:
        stage = 'train-2048'
        if True:
            h = _h('long', SEED, r['id']) / 2**64
            if h < LONG_FRACTION and len(r['text']) >= LONG_MIN_TOKENS * 3.5:
                q = h / LONG_FRACTION
                stage = 'long-8192' if q < LONG_SPLIT[0] else 'long-16384' if q < LONG_SPLIT[0] + LONG_SPLIT[1] else 'long-32768'
    width = int(stage.rsplit('-', 1)[1])
    marker = [tt.MARKER_ID] if r['mode'] == 'placeholder' else []
    payload = width - 2 - len(marker)
    out = []
    for n, (ids, keys) in enumerate(_segment_units(r, payload)):
        full = [BOS] + marker + ids + [EOS]
        fkeys = [None] * (1 + len(marker)) + keys + [None]
        m = unit_mask(full, fkeys)
        ph = sum(1 for t in ids if tt.MARKER_ID <= t < tt.FIRST_FREE)
        meta = {'id': f"{r['id']}#u{n}", 'segment': r['id'], 'doc': r['doc'], 'source': r['source'],
                'license': r['license'], 'split': r['split'], 'mode': r['mode'], 'n': len(full),
                'url': r.get('url'), 'source_sha256': r.get('source_sha256'),
                'targets': int(m.sum()), 'placeholder_tokens': ph}
        out.append((stage, meta, np.asarray(full, dtype='<u2'), m))
    return r['doc'], out


# ---------------------------------------------------------------------------------------
# Row packing and writing
# ---------------------------------------------------------------------------------------

def pack_rows(units, width):
    """First-fit into a bounded pool of open rows, in the given (shuffled) order."""
    rows = []
    open_rows = []   # [fill, [unit indices]]
    for ui, (meta, ids, m) in enumerate(units):
        n = len(ids)
        placed = False
        for r in open_rows:
            if r[0] + n <= width:
                r[1].append(ui)
                r[0] += n
                placed = True
                break
        if not placed:
            if len(open_rows) >= 64:
                open_rows.sort(key=lambda r: -r[0])
                rows.append(open_rows.pop(0)[1])
            open_rows.append([n, [ui]])
        open_rows = [r for r in open_rows if not (width - r[0] < 16 and rows.append(r[1]) is None)]
    rows.extend(r[1] for r in sorted(open_rows, key=lambda r: -r[0]))
    return rows


def write_stage(dest: Path, units, width, tokenizer: Path, extra: dict):
    dest.mkdir(parents=True, exist_ok=False)
    rows = pack_rows(units, width)
    nrows = len(rows)
    arr = np.full((nrows, width), PAD, dtype='<u2')
    mask = np.zeros((nrows, width), dtype=np.uint8)
    nonpad = targets = masked = 0
    with open(dest / 'units.jsonl', 'w') as L:
        for ri, row in enumerate(rows):
            off = 0
            for ui in row:
                meta, ids, m = units[ui]
                arr[ri, off:off + len(ids)] = ids
                mask[ri, off:off + len(ids)] = m
                meta = dict(meta, row=ri, offset=off)
                L.write(json.dumps(meta, separators=(',', ':')) + '\n')
                off += len(ids)
                nonpad += len(ids)
                targets += int(m.sum())
            # nothing after `off` is a target (PAD)
    masked = nonpad - targets
    arr.tofile(dest / 'train.scrambled.u16')
    np.packbits(mask.reshape(-1), bitorder='little').tofile(dest / 'train.lossmask.u8')
    files = {p.name: _sha(p) for p in dest.iterdir()}
    phys = nrows * width
    by_source = Counter()
    by_mode = Counter()
    for meta, ids, m in units:
        by_source[meta['source']] += len(ids)
        by_mode[meta['mode']] += len(ids)
    ph_tokens = sum(meta['placeholder_tokens'] for meta, _, _ in units)
    met = {'version': 1, 'format': 'typed-redaction-v1', 'width': width, 'shard_width': width,
           'arm': 'scrambled-only', 'split': extra.get('split', 'train'), 'rows': nrows,
           'units': len(units), 'physical_positions': phys, 'nonpad_tokens': nonpad,
           'supervised_targets': targets, 'masked_nonpad_positions': masked,
           'padding': phys - nonpad, 'utilization': nonpad / phys if phys else 0,
           'valid_targets': targets, 'placeholder_tokens': ph_tokens,
           'nonpad_by_source': dict(by_source), 'nonpad_by_mode': dict(by_mode),
           'loss_mask': 'train.lossmask.u8',
           'loss_mask_encoding': "np.packbits(mask.reshape(-1), bitorder='little'); 1 = target allowed",
           'tokenizer_sha256': _sha(tokenizer), 'sha256': files, 'shuffle_seed': SEED,
           'shuffle': 'units ordered by SHA256(seed, NUL, unit id); first-fit into 64 open rows', **extra}
    (dest / 'metrics.json').write_text(json.dumps(met, indent=1) + '\n')
    print(dest.name, json.dumps({k: met[k] for k in ('rows', 'units', 'nonpad_tokens', 'supervised_targets', 'masked_nonpad_positions', 'utilization')}))
    return met


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def tranche_hash(doc: str) -> float:
    """Fixed per-document number in [0, 1) used to split a source across tranches."""
    return _h('tranche', SEED, doc) / 2**64


def pack(corpus: Path, tokenizer: Path, out: Path, workers: int, shards=None, doc_range=None, range_sources=()):
    """Pack the given shards.  For sources in ``range_sources`` only documents with
    ``doc_range[0] <= tranche_hash(doc) < doc_range[1]`` are included, so an
    early-finishing source can be spread over several tranches."""
    out.mkdir(parents=True, exist_ok=True)
    shards = shards or done_shards(corpus)
    range_sources = set(range_sources or ())
    sel = Counter()
    drop = load_drop(corpus)
    stages = defaultdict(list)
    t0 = time.time()

    def lines():
        for sh in shards:
            yield from shard_lines(sh)

    def shard_lines(sh):
        for line in iter_segments(corpus, [sh]):
            # cheap pre-filter without full JSON parse of the text
            m = re.search(r'"doc":"((?:[^"\\]|\\.)*)"', line)
            doc = json.loads('"' + m.group(1) + '"')
            if doc in drop:
                sel['dropped_duplicate_segments'] += 1
                continue
            if range_sources:
                src = re.search(r'"source":"([^"]*)"', line).group(1)
                if (src in range_sources or sh in range_sources) and not (doc_range[0] <= tranche_hash(doc) < doc_range[1]):
                    sel['held_for_other_tranches'] += 1
                    continue
            sel['segments_in'] += 1
            yield line
    with mp.Pool(workers, initializer=_init_sp, initargs=(str(tokenizer),)) as pool:
        for k, (doc, units) in enumerate(pool.imap(process_segment, lines(), chunksize=8)):
            for stage, meta, ids, m in units:
                stages[stage].append((meta, ids, m))
            if k % 20000 == 0:
                print(f'{k} segments, {time.time() - t0:.0f}s', {s: len(v) for s, v in stages.items()}, flush=True)
    manifest = {}
    for stage, units in sorted(stages.items()):
        units.sort(key=lambda u: hashlib.sha256(f"{SEED}\0{u[0]['id']}".encode()).digest())
        width = int(stage.rsplit('-', 1)[1])
        manifest[stage] = write_stage(out / stage, units, width, tokenizer,
                                      {'split': 'heldout' if stage.startswith('heldout') else 'train',
                                       'stage': stage, 'input_shards': shards,
                                       'doc_range': list(doc_range) if doc_range else None,
                                       'doc_range_sources': sorted(range_sources),
                                       'selection_counts': dict(sel)})
    (out / 'pack-summary.json').write_text(json.dumps({s: {k: v for k, v in m.items() if k != 'sha256'}
                                                         for s, m in manifest.items()}, indent=1))
    print('packed in', round(time.time() - t0), 's')


def verify(d: Path, tokenizer: Path, sample: int = 2000):
    """Hashes, shape, mask/pad consistency, unit boundaries, controls only where allowed."""
    m = json.loads((d / 'metrics.json').read_text())
    for k, v in m['sha256'].items():
        assert _sha(d / k) == v, k
    w = m['width']
    arr = np.memmap(d / 'train.scrambled.u16', dtype='<u2', mode='r').reshape(-1, w)
    bits = np.fromfile(d / 'train.lossmask.u8', dtype=np.uint8)
    mask = np.unpackbits(bits, bitorder='little')[:arr.size].reshape(-1, w)
    assert arr.shape[0] == m['rows']
    assert int((arr != PAD).sum()) == m['nonpad_tokens'], 'nonpad'
    assert int(mask.sum()) == m['supervised_targets'], 'targets'
    assert not mask[arr == PAD].any(), 'PAD positions must be masked'
    assert not mask[arr == BOS].any(), 'BOS positions must be masked'
    assert not mask[arr == tt.MARKER_ID].any(), 'marker positions must be masked'
    assert not ((arr >= 4) & (arr < 14)).any(), 'chat controls in pretraining rows'
    # right padding only: once PAD starts in a row, the rest is PAD
    first_pad = np.where((arr == PAD).any(1), (arr == PAD).argmax(1), w)
    for i in range(0, arr.shape[0], max(1, arr.shape[0] // sample)):
        assert (arr[i, first_pad[i]:] == PAD).all(), f'row {i}: non-right padding'
    # every unit starts with BOS and ends with EOS at its recorded offset
    n = 0
    with open(d / 'units.jsonl') as L:
        for line in L:
            u = json.loads(line)
            row = arr[u['row']]
            assert row[u['offset']] == BOS and row[u['offset'] + u['n'] - 1] == EOS, u['id']
            n += 1
    assert n == m['units']
    return {'rows': int(arr.shape[0]), 'units': n, 'nonpad': m['nonpad_tokens'],
            'targets': m['supervised_targets'], 'masked_nonpad': m['masked_nonpad_positions'],
            'physical': m['physical_positions'], 'hashes': 'ok', 'checks': 'ok'}


def deep_check(corpus: Path, d: Path, tokenizer: Path, n: int = 300):
    """Re-derive sampled units from their source segments; compare IDs, mask and text."""
    _init_sp(str(tokenizer))
    arr = np.memmap(d / 'train.scrambled.u16', dtype='<u2', mode='r')
    w = json.loads((d / 'metrics.json').read_text())['width']
    arr = arr.reshape(-1, w)
    mask = np.unpackbits(np.fromfile(d / 'train.lossmask.u8', dtype=np.uint8), bitorder='little')[:arr.size].reshape(-1, w)
    units = [json.loads(l) for l in open(d / 'units.jsonl')]
    shards = json.loads((d / 'metrics.json').read_text()).get('input_shards')
    # Some sources reuse record ids (ids numbered per site, for example); a segment id that occurs
    # more than once in the input is ambiguous for this lookup and is skipped.
    seen_ids = Counter()
    for line in iter_segments(corpus, shards):
        m = re.search(r'"id":"((?:[^"\\]|\\.)*)"', line)
        seen_ids[m.group(1)] += 1
    units = [u for u in units if seen_ids[u['segment']] == 1]
    rng = random.Random(SEED)
    pick = {u['segment']: [] for u in rng.sample(units, min(n, len(units)))}
    for u in units:
        if u['segment'] in pick:
            pick[u['segment']].append(u)
    ok = text_ok = 0
    for line in iter_segments(corpus, shards):
        m = re.search(r'"id":"((?:[^"\\]|\\.)*)"', line)
        sid = json.loads('"' + m.group(1) + '"')
        if sid not in pick:
            continue
        r = json.loads(line)
        _, derived = process_segment(line)
        by_id = {meta['id']: (ids, mk) for _, meta, ids, mk in derived}
        joined = []
        for u in sorted(pick[sid], key=lambda u: int(u['id'].rsplit('#u', 1)[1])):
            ids, mk = by_id[u['id']]
            row = arr[u['row'], u['offset']:u['offset'] + u['n']]
            assert np.array_equal(row, ids), u['id']
            assert np.array_equal(mask[u['row'], u['offset']:u['offset'] + u['n']], mk), u['id']
            ok += 1
        # whole segment: concatenated unit payloads decode to the redacted text
        payload = []
        for _, meta, ids, mk in derived:
            body = [int(t) for t in ids[1:-1] if int(t) != tt.MARKER_ID]
            payload.extend(body)
        if tt.decode_redacted(_SP, payload) == r['text']:
            text_ok += 1
        else:
            print('decode mismatch', sid)
    return {'units_rederived_equal': ok, 'segments_decoded_exact': text_ok, 'segments_checked': len(pick),
            'ambiguous_segment_ids_skipped': sum(1 for v in seen_ids.values() if v > 1)}


def slice_stage(d: Path, out: Path, rows: int):
    """First ``rows`` rows of a stage as a self-contained stage directory."""
    m = json.loads((d / 'metrics.json').read_text())
    w = m['width']
    arr = np.memmap(d / 'train.scrambled.u16', dtype='<u2', mode='r').reshape(-1, w)[:rows]
    mask = np.unpackbits(np.fromfile(d / 'train.lossmask.u8', dtype=np.uint8, count=rows * w // 8),
                         bitorder='little').reshape(-1, w)
    out.mkdir(parents=True, exist_ok=False)
    np.asarray(arr).tofile(out / 'train.scrambled.u16')
    np.packbits(mask.reshape(-1), bitorder='little').tofile(out / 'train.lossmask.u8')
    with open(d / 'units.jsonl') as L, open(out / 'units.jsonl', 'w') as O:
        for line in L:
            if json.loads(line)['row'] < rows:
                O.write(line)
    nonpad = int((arr != PAD).sum())
    tg = int(mask.sum())
    m2 = dict(m, rows=rows, physical_positions=rows * w, nonpad_tokens=nonpad, supervised_targets=tg,
              valid_targets=tg, masked_nonpad_positions=nonpad - tg, padding=rows * w - nonpad,
              utilization=nonpad / (rows * w), units=sum(1 for _ in open(out / 'units.jsonl')),
              sliced_from={'dir': d.name, 'rows': [0, rows], 'parent_sha256': m['sha256']})
    m2['sha256'] = {p.name: _sha(p) for p in out.iterdir()}
    (out / 'metrics.json').write_text(json.dumps(m2, indent=1) + '\n')
    return {k: m2[k] for k in ('rows', 'units', 'nonpad_tokens', 'supervised_targets')}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=('dedup', 'tokenizer', 'pack', 'verify', 'deepcheck', 'fitsample', 'slice'))
    ap.add_argument('--rows', type=int, default=512)
    ap.add_argument('--samples', nargs='*', type=Path, help='fit from exported samples (tokenizer)')
    ap.add_argument('--corpus', type=Path)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--dir', type=Path)
    ap.add_argument('--tokenizer', type=Path)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--sample-chars', type=float, default=2.5e8)
    ap.add_argument('--sample-pct', type=int, default=6, help='percent of train segments eligible for the fit sample')
    ap.add_argument('--shards', nargs='*', help='source/shard names to pack (default: all finished)')
    ap.add_argument('--doc-range', nargs=2, type=float, help='LO HI: tranche_hash range for --doc-range-sources')
    ap.add_argument('--doc-range-sources', nargs='*', default=(), help='source names or source/shard names the range applies to')
    a = ap.parse_args()
    if a.cmd == 'dedup':
        dedup(a.corpus)
    elif a.cmd == 'tokenizer':
        fit_tokenizer(a.corpus, a.out, a.sample_chars, a.workers, a.sample_pct, a.samples)
    elif a.cmd == 'fitsample':
        export_sample(a.corpus, a.out, a.sample_pct)
    elif a.cmd == 'pack':
        pack(a.corpus, a.tokenizer, a.out, a.workers, a.shards, a.doc_range, a.doc_range_sources)
    elif a.cmd == 'slice':
        print(json.dumps(slice_stage(a.dir, a.out, a.rows)))
    elif a.cmd == 'deepcheck':
        print(json.dumps(deep_check(a.corpus, a.dir, a.tokenizer), indent=1))
    else:
        print(json.dumps(verify(a.dir, a.tokenizer), indent=1))


if __name__ == '__main__':
    main()
