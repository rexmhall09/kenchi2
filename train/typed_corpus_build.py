"""Build a typed-redacted pretraining corpus from your own text collections.

Input: ``RAW/<source>/*.jsonl`` (or ``.jsonl.gz``), one record per line::

    {"id": "unique id within the source", "text": "the document",
     "group": "work key (optional: a book or site id; the whole group lands in one split)",
     "license": "licence string (optional; see --license-allow)", "title": "...", "url": "..."}

The same fields are also read from a ``metadata`` object (``metadata.license``, ``metadata.title``,
``metadata.url``) if they are not at the top level.

Pipeline, per source file:

1. **Rights** (optional): with ``--license-allow REGEX`` only records whose licence string matches are
   kept; the rest are dropped and counted. Without it every record is kept: make sure you may use them.
2. **Split by work** before anything is fitted: a record's group key is hashed with the seed; ~1% of
   groups are held out.  Every record of a group lands in the same split.
3. **Cleaning**: very short records are dropped; ``--trim-references`` cuts a trailing reference list.
   **English check** per paragraph by function-word rate; non-English paragraphs are dropped and
   counted, never silently.
4. **Redaction** with :mod:`typed_redact` (spaCy ``en_core_web_sm`` NER + rules),
   placeholder mode for most documents, natural invented-name mode for a fixed
   hash-selected fraction.
5. **Near-duplicate fingerprints**: winnowed 8-word shingle hashes per document, so
   ``typed_corpus_pack dedup`` can drop editions of the same text after the fact.

Outputs (resumable: a finished file has a ``.done`` file and is skipped):

* ``segments/<source>/<file>.jsonl.zst`` - one JSON record per namespace segment
  with provenance (source, record id, group, licence, title/url, split, mode) and
  the redacted text.  Held-out records also carry the original paragraphs, for audits.
* ``fingerprints/<source>/<file>.jsonl`` - per-document dedup anchors.
* ``progress.json`` and ``shards/<source>/<file>.json`` - counts.

Usage::

    python -m train.typed_corpus_build --raw RAW --out OUT --workers 8 \
        --common-words train/common_words_v4.txt --sources books essays:6e8 ...

``<source>:<max_kept_chars>`` caps the characters kept from one source.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

try:
    from train import typed_redact as tr
except ImportError:  # run as a standalone script next to typed_redact.py
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import typed_redact as tr

ALLOWED_LICENSE = None   # set from --license-allow
TRIM_REFERENCES = False  # set from --trim-references
HELDOUT_FRACTION = 0.01
STOPWORDS = frozenset('''the of and to a in that is was he for it with as his on be at by i this had not
are but from or have an they which one you were her all she there would their we him been has when who
will more no if out so said what up its about into than them can only other new some could time these two
may then do first any my now such like our over man me even most made after also did many before must
through back years where much your way well down should because each just those people how too little
state good very make world still own see men work long get here between both life being under never day
same another know while last might us great old year off come since against go came right used take three'''.split())
REF_HEADER = re.compile(r'(?i)^\W{0,6}(references|bibliography|works cited|literature cited)\W{0,3}$')
MIN_DOC_CHARS = 500
DOC_TIMEOUT_S = 240
ONLY_SPLIT = os.environ.get('TYPED_ONLY_SPLIT', '')   # 'heldout': quick audit pass


def _field(rec: dict, key: str):
    v = rec.get(key)
    return v if v is not None else (rec.get('metadata') or {}).get(key)


def group_key(source: str, rec: dict) -> str:
    g = _field(rec, 'group')
    if g:
        return 'group:' + str(g)
    return 'doc:' + str(_field(rec, 'url') or rec.get('id'))


def record_id(source: str, rec: dict) -> str:
    return f"{source}:{rec.get('id')}"


def split_of(seed: int, source: str, group: str) -> str:
    h = int.from_bytes(hashlib.sha256(f'split\0{seed}\0{source}\0{group}'.encode()).digest()[:8], 'big')
    return 'heldout' if h / 2**64 < HELDOUT_FRACTION else 'train'


def english_ok(p: str) -> bool:
    words = re.findall(r"[a-z]+", p.lower())
    if len(words) < 8:
        return True
    return sum(w in STOPWORDS for w in words) / len(words) >= 0.15


def clean_paragraphs(source: str, text: str, counts: Counter) -> list[str]:
    paras = tr.split_paragraphs(tr.normalize_text(text))
    if TRIM_REFERENCES:
        for i, p in enumerate(paras):
            if i > 5 and REF_HEADER.match(p.strip('# *')):
                counts['drop_reference_sections'] += 1
                paras = paras[:i]
                break
    out = []
    for p in paras:
        if english_ok(p):
            out.append(p)
        else:
            counts['drop_non_english_paras'] += 1
            counts['drop_non_english_chars'] += len(p)
    return out


def fingerprints(paras: list[str], max_anchors: int = 400) -> list[int]:
    words = re.findall(r'[a-z0-9]+', ' '.join(paras).lower())
    anchors = set()
    for i in range(0, max(0, len(words) - 7)):
        h = int.from_bytes(hashlib.blake2b(' '.join(words[i:i + 8]).encode(), digest_size=8).digest(), 'big')
        if h % 32 == 0:
            anchors.add(h >> 1)
            if len(anchors) >= max_anchors:
                break
    return sorted(anchors)


# ---------------------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------------------
_NLP = None
_COMMON = None
_ARGS = None


def _init(common_path, seed, natural_fraction, license_allow=None, trim_references=False):
    global _NLP, _COMMON, _ARGS, ALLOWED_LICENSE, TRIM_REFERENCES
    ALLOWED_LICENSE = re.compile(license_allow) if license_allow else None
    TRIM_REFERENCES = trim_references
    _NLP = tr.load_nlp()
    _COMMON = frozenset(Path(common_path).read_text().split())
    _ARGS = (seed, natural_fraction)


class _DocTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise _DocTimeout()


def process_record(job):
    """Process one record with a wall-clock limit; a document that exceeds it is
    dropped and counted (``drop_timeout``), never silently truncated."""
    import signal
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(DOC_TIMEOUT_S)
    try:
        return _process_record(job)
    except Exception as exc:  # noqa: BLE001 - one bad document must not stop a shard
        if isinstance(exc, _DocTimeout):
            rec = json.loads(job[1])
            c = Counter(drop_timeout=1, drop_timeout_chars=len(rec.get('text', '')))
            print(json.dumps({'timeout_doc': f"{job[0]}:{rec.get('id')}", 'chars': len(rec.get('text', ''))}), flush=True)
            return None, None, c
        rec = json.loads(job[1])
        print(json.dumps({'error_doc': f"{job[0]}:{rec.get('id')}", 'error': repr(exc)[:200]}), flush=True)
        return None, None, Counter(drop_error=1, drop_error_chars=len(rec.get('text', '')))
    except _DocTimeout:  # pragma: no cover - handled above
        rec = json.loads(job[1])
        c = Counter(drop_timeout=1, drop_timeout_chars=len(rec.get('text', '')))
        print(json.dumps({'timeout_doc': f"{job[0]}:{rec.get('id')}", 'chars': len(rec.get('text', ''))}), flush=True)
        return None, None, c
    finally:
        signal.alarm(0)


def _process_record(job):
    source, rec_line = job
    seed, natural_fraction = _ARGS
    rec = json.loads(rec_line)
    counts = Counter()
    lic = str(_field(rec, 'license') or '')
    if ALLOWED_LICENSE is not None and not ALLOWED_LICENSE.search(lic):
        counts['drop_license'] += 1
        counts['drop_license_chars'] += len(rec.get('text', ''))
        return None, None, counts
    rid = record_id(source, rec)
    group = group_key(source, rec)
    split = split_of(seed, source, group)
    if ONLY_SPLIT and split != ONLY_SPLIT:
        counts['skipped_other_split'] += 1
        return None, None, counts
    paras = clean_paragraphs(source, rec.get('text', ''), counts)
    chars = sum(len(p) for p in paras)
    if chars < MIN_DOC_CHARS:
        counts['drop_short_docs'] += 1
        return None, None, counts
    docs = list(_NLP.pipe(paras, batch_size=128))
    mode = tr.choose_mode(rid, seed, natural_fraction)
    segs = tr.redact_document(rid, paras, docs, mode, seed, _COMMON)
    src_sha = hashlib.sha256('\n\n'.join(paras).encode()).hexdigest()
    out = []
    for s in segs:
        r = {'id': f'{rid}#s{s.index}', 'doc': rid, 'source': source, 'group': group, 'split': split,
             'license': lic, 'title': _field(rec, 'title'), 'url': _field(rec, 'url'), 'mode': s.mode,
             'seg': s.index, 'text': s.text, 'mentions': s.mentions, 'stats': s.stats,
             'source_sha256': src_sha, 'redactor': getattr(tr, 'REDACTOR_VERSION', 'typed-redact-v3')}
        out.append(r)
        counts['segments'] += 1
        counts['budget_splits'] += s.stats.get('budget_splits', 0)
    if split == 'heldout' and out:
        out[0]['original_paragraphs'] = paras
    counts['docs'] += 1
    counts[f'docs_{mode}'] += 1
    counts['chars_kept'] += chars
    fp = {'doc': rid, 'group': group, 'split': split, 'chars': chars, 'sha256': src_sha,
          'anchors': fingerprints(paras)}
    return out, fp, counts


# ---------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------

def iter_records(path: Path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                yield line


def source_files(d: Path):
    return sorted(list(d.glob('*.jsonl')) + list(d.glob('*.jsonl.gz')))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw', type=Path, required=True, help='dir with <source>/*.jsonl or *.jsonl.gz')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--sources', nargs='+', required=True,
                    help='ordered list of <source>[:max_kept_chars]; files processed in name order')
    ap.add_argument('--workers', type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument('--common-words', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=20261201)
    ap.add_argument('--natural-fraction', type=float, default=0.15)
    ap.add_argument('--license-allow', default=None, help='keep only records whose licence string matches this regex')
    ap.add_argument('--trim-references', action='store_true', help='cut a trailing "References" / "Bibliography" section')
    a = ap.parse_args()
    import zstandard as zstd

    a.out.mkdir(parents=True, exist_ok=True)
    pool = mp.Pool(a.workers, initializer=_init, initargs=(str(a.common_words), a.seed, a.natural_fraction,
                                                           a.license_allow, a.trim_references))
    total = Counter()
    t0 = time.time()
    for spec in a.sources:
        source, _, cap = spec.partition(':')
        cap = float(cap) if cap else float('inf')
        kept_src = 0
        for shard in source_files(a.raw / source):
            name = shard.name.replace('.jsonl.gz', '').replace('.jsonl', '')
            seg_path = a.out / 'segments' / source / f'{name}.jsonl.zst'
            done = seg_path.with_suffix('.done')
            stat_path = a.out / 'shards' / source / f'{name}.json'
            if done.exists():
                c = Counter(json.loads(stat_path.read_text())['counts'])
                total.update(c)
                kept_src += c['chars_kept']
                continue
            if kept_src >= cap:
                break
            seg_path.parent.mkdir(parents=True, exist_ok=True)
            fp_path = a.out / 'fingerprints' / source / f'{name}.jsonl'
            fp_path.parent.mkdir(parents=True, exist_ok=True)
            stat_path.parent.mkdir(parents=True, exist_ok=True)
            counts = Counter()
            ts = time.time()
            tmp = seg_path.with_suffix('.tmp')
            with open(tmp, 'wb') as raw_f, open(fp_path.with_suffix('.tmp'), 'w') as fpf:
                zw = zstd.ZstdCompressor(level=6, threads=2).stream_writer(raw_f)
                w = io.TextIOWrapper(zw, encoding='utf-8')

                dispatched = [0]

                def jobs():
                    # The pool reads ahead, so the cap is applied to dispatched raw text
                    # (an upper bound on what is kept), not to results.
                    for line in iter_records(shard):
                        if kept_src + dispatched[0] >= cap:
                            return
                        dispatched[0] += max(0, len(line) - 400)
                        yield (source, line)
                for out, fp, c in pool.imap(process_record, jobs(), chunksize=1):
                    counts.update(c)
                    if out:
                        for r in out:
                            w.write(json.dumps(r, ensure_ascii=False, separators=(',', ':')) + '\n')
                        fpf.write(json.dumps(fp, separators=(',', ':')) + '\n')
                    if counts['docs'] % 20 == 0 and counts['docs']:
                        _progress(a.out, total + counts, t0, f'{source}/{name}')
                w.flush()
                w.close()
            os.replace(tmp, seg_path)
            os.replace(fp_path.with_suffix('.tmp'), fp_path)
            stat_path.write_text(json.dumps({'source': source, 'shard': name, 'seconds': time.time() - ts,
                                             'counts': dict(counts)}, indent=1))
            done.write_text('ok\n')
            total.update(counts)
            kept_src += counts['chars_kept']
            _progress(a.out, total, t0, f'{source}/{name} done')
    pool.close()
    pool.join()
    _progress(a.out, total, t0, 'ALL DONE')


def _progress(out, counts, t0, where):
    el = time.time() - t0
    rec = {'where': where, 'elapsed_s': round(el), 'chars_kept': counts['chars_kept'],
           'chars_per_s': round(counts['chars_kept'] / max(el, 1)), 'counts': dict(counts),
           'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (out / 'progress.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ('where', 'elapsed_s', 'chars_kept', 'chars_per_s', 'time')}), flush=True)


if __name__ == '__main__':
    main()
