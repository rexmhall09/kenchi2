"""Late, cheap tokenization of fine-tuning episodes (re-run whenever the tokenizer changes).

    python -m train.sft_encode --episodes DATA/train.jsonl --tokenizer TOK/tokenizer.model \
        --out ENC/train --max-len 16384

Rendering is exactly the runtime ReasonCodec (kenchi2.reason_wire): BOS, <|tools|>+tools,
then each message; assistant messages render as [<|assistant|>] + target, where target
= <|reason_start|> trace <|reason_end|> content-or-call EOS. Only assistant messages with
train != False are supervised (their target tokens, including EOS). The role token itself
is prompt. Output: tokens.u16, mask.u8, index.i64 ([offset, length] per episode),
meta.jsonl and encode.json (counts, length histogram, copyability, placeholder audit).

`fit_rehearsal_tokenizer` builds a THROWAWAY 16,384-piece tokenizer with the contract
layout (0-3 UNK/BOS/EOS/PAD, 4-11 chat controls, 12-13 reason controls) for dry runs of the pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


CONTRACT = ['<|system|>', '<|user|>', '<|assistant|>', '<|tool|>', '<|tools|>', '<|tool_call|>',
            '<|tool_result|>', '<|end|>', '<|reason_start|>', '<|reason_end|>']
REHEARSAL_PLACEHOLDERS = ['<|PER|>', '<|LOC|>', '<|ORG|>', '<|DATE|>', '<|NUM|>', '<|MISC|>']


def check_layout(sp):
    if (sp.unk_id(), sp.bos_id(), sp.eos_id(), sp.pad_id()) != (0, 1, 2, 3):
        raise ValueError('tokenizer special ids must be UNK/BOS/EOS/PAD = 0/1/2/3')
    got = [sp.id_to_piece(i) for i in range(4, 14)]
    if got != CONTRACT:
        raise ValueError(f'control layout mismatch: {got}')
    for i in range(4, 14):
        if not sp.is_control(i):
            raise ValueError(f'piece {i} is not CONTROL')


def placeholder_ids(sp, readme=None):
    """IDs the chat model must never emit: every CONTROL/USER_DEFINED piece above 13 plus any
    piece shaped like <|...|>, plus any listed in the tokenizer README (lines with `id`)."""
    ids = set()
    for i in range(14, len(sp)):
        piece = sp.id_to_piece(i)
        if sp.is_control(i) or re.fullmatch(r'<\|[^|]+\|>', piece) or re.fullmatch(r'\[[A-Z]+:\d+\]', piece):
            ids.add(i)
    if readme and Path(readme).exists():
        for line in Path(readme).read_text().splitlines():
            if re.search(r'placeholder', line, re.I):
                for x in re.findall(r'\b(\d{2,5})\b', line):
                    if 14 <= int(x) < len(sp):
                        ids.add(int(x))
    return sorted(ids)


def fit_rehearsal_tokenizer(texts_file, out_dir, vocab=16384, placeholders=True):
    import sentencepiece as spm
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=str(texts_file), model_prefix=str(out / 'tokenizer'), vocab_size=vocab, model_type='bpe',
        character_coverage=0.9995, byte_fallback=True, split_digits=True, add_dummy_prefix=False,
        remove_extra_whitespaces=False, normalization_rule_name='identity', unk_id=0, bos_id=1, eos_id=2,
        pad_id=3, control_symbols=CONTRACT, user_defined_symbols=REHEARSAL_PLACEHOLDERS if placeholders else [],
        input_sentence_size=1_500_000, shuffle_input_sentence=True, max_sentence_length=8192,
        allow_whitespace_only_pieces=True, num_threads=4)
    return out / 'tokenizer.model'


# ------------------------------------------------------------------ rendering

class WrappedSP:
    """SentencePiece proxy routing text encode/decode through a tokenizer's text wrapper
    (e.g. typed_tokenizer.encode_text/decode_text: leading-space and newline convention).
    Every other attribute is the real processor's, so Codec/ReasonCodec work unchanged."""

    def __init__(self, sp, mod):
        self._sp, self._mod = sp, mod

    def __getattr__(self, k):
        return getattr(self._sp, k)

    def __len__(self):
        return len(self._sp)

    def encode(self, text, out_type=int, **kw):
        if out_type is not int:
            raise ValueError('wrapped encode supports out_type=int only')
        return self._mod.encode_text(self._sp, text)

    def decode_ids(self, ids):
        return self._mod.decode_text(self._sp, ids)

    decode = decode_ids


def load_wrapper(path):
    import importlib.util
    import sys
    path = Path(path)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))      # typed_tokenizer imports typed_redact
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def apply_wrapper(codec, wrapper):
    """Route text through the tokenizer's wrapper UNLESS the runtime codec already does
    (kenchi2/textconv.maybe_wrap wraps the typed tokenizer automatically since 2026-12-01;
    wrapping twice inserts a stray '▁' at every convention space)."""
    if wrapper and type(codec.sp).__name__ not in ('TextWrappedSP', 'WrappedSP'):
        codec.sp = WrappedSP(codec.sp, load_wrapper(wrapper))
    return codec


def codec_for_tokenizer(tok, wrapper=None):
    import sys
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from kenchi2.reason_wire import ReasonCodec
    return apply_wrapper(ReasonCodec(tok), wrapper)


def render(codec, episode, upto=None):
    """ids, supervise mask, per-message spans. upto=k renders messages[:k] (no final role)."""
    msgs = episode['messages'][:upto] if upto is not None else episode['messages']
    ids = [codec.bos_id]
    if episode.get('tools'):
        from kenchi2.codec import tools_text
        ids.append(codec.tools_id())
        ids += codec.text_ids(tools_text(episode['tools']))
    sup = [0] * len(ids)
    spans = []
    for m in msgs:
        if m['role'] == 'assistant':
            clean = {k: v for k, v in m.items() if k != 'train'}
            t = codec.target(clean)
            ids.append(codec.role_id('assistant'))
            sup.append(0)
            start = len(ids)
            ids += t
            sup += [1 if m.get('train', True) else 0] * len(t)
            spans.append((start, len(ids)))
        else:
            r = codec._render_message(m)
            ids += r
            sup += [0] * len(r)
            spans.append(None)
    return ids, sup, spans


def is_subseq(seq, hay):
    n = len(seq)
    if not n:
        return False
    first = seq[0]
    for i in range(len(hay) - n + 1):
        if hay[i] == first and hay[i:i + n] == seq:
            return True
    return False


def copy_check(codec, ids, spans, episode):
    """Is the answer value, as tokenized inside the final assistant answer, a verbatim
    token subsequence of everything before that answer?"""
    g = episode.get('grade') or {}
    if g.get('kind') != 'answer' or not g.get('aliases'):
        return None
    last = [i for i, m in enumerate(episode['messages']) if m['role'] == 'assistant' and m.get('content')]
    if not last:
        return None
    k = last[-1]
    content = episode['messages'][k]['content']
    vals = [v for v in g['aliases'] if v in content] or [v for v in g['aliases'] if v.lower() in content.lower()]
    if not vals:
        return dict(rendered=False, copyable=False)
    v = max(vals, key=len)
    tgt = codec.text_ids(content)
    cands = [codec.text_ids(' ' + v), codec.text_ids(v)]
    rendered = next((c for c in cands if is_subseq(c, tgt)), None)
    if rendered is None:
        return dict(rendered=False, copyable=False)
    s, _ = spans[k]
    return dict(rendered=True, copyable=is_subseq(rendered, ids[:s]), with_space=rendered == cands[0])


def replay_paragraphs(path, max_len):
    """Plain-prose replay: JSONL {title, text} at `path`. If the file is missing it is written once from the
    TRAIN-split paragraphs of the reading/multi-hop files (train.sft_sources, $KENCHI_READING / $KENCHI_MULTIHOP),
    held-out titles excluded. Replay limits drift on ordinary English during fine-tuning."""
    path = Path(path)
    if path.exists():
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    from train.sft_sources import load_all
    d = load_all()
    held = {a['title'] for a in d['heldout']['articles']} | {t for h in d['heldout']['hops'] for t, _, _ in h.gold} \
        | {t for h in d['heldout']['hops'] for t, _ in h.distractors}
    seen, out = set(), []
    for a in d['train']['articles']:
        for p in a['paras']:
            if p.title not in held and p.text not in seen and len(p.text.split()) >= 40:
                seen.add(p.text); out.append(dict(title=p.title, text=p.text))
    for h in d['train']['hops']:
        for t, ss, *_ in list(h.gold) + list(h.distractors):
            x = ' '.join(ss)
            if t not in held and x not in seen and len(x.split()) >= 40:
                seen.add(x); out.append(dict(title=t, text=x))
    import random as _r
    _r.Random(11).shuffle(out)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out))
    return out


def encode(episodes, tok, out, max_len, placeholder_readme=None, wrapper=None, exclude=(), replay=None, replay_share=0.0,
           family_weights=None, drop_traces='none', reply_format='standalone'):
    import sentencepiece as spm
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=str(tok))
    check_layout(sp)
    codec = codec_for_tokenizer(tok, wrapper)
    banned = set(placeholder_ids(sp, placeholder_readme))
    toks = open(out / 'tokens.u16', 'wb')
    masks = open(out / 'mask.u8', 'wb')
    index = []
    meta = open(out / 'meta.jsonl', 'w')
    stats = Counter()
    copy = Counter()
    lens = Counter()
    fam_tokens = Counter()
    fam_sup = Counter()
    dropped = Counter()
    off = 0
    with open(episodes) as f:
        for line in f:
            e = json.loads(line)
            if e['family'] in exclude:
                stats['excluded_family_episodes'] += 1
                continue
            copies = 1
            if family_weights and e['family'] in family_weights:
                # deterministic per-episode subsample (<1) or repeat (>1) by family
                w = float(family_weights[e['family']])
                whole, frac = int(w), w - int(w)
                u = int(hashlib.sha256(e.get('id', line[:200]).encode()).hexdigest()[:8], 16) / 2**32
                copies = whole + (1 if u < frac else 0)
                if copies == 0:
                    stats['family_weight_dropped'] += 1
                    continue
            for m in e['messages']:
                if m['role'] != 'assistant':
                    continue
                if reply_format == 'short' and m.get('alt_short'):
                    m['content'] = m['alt_short']
                if drop_traces == 'all' or (drop_traces == 'search' and (m.get('tool_calls') or re.search(r'\[\d+\]', m.get('content') or ''))):
                    m.pop('reasoning_content', None)
                m.pop('alt_short', None)
            if e.get('raw_text') is not None:     # plain next-token text, every token after BOS supervised
                ids = [codec.bos_id] + codec.text_ids(e['raw_text'])[:max_len - 2] + [codec.eos_id]
                sup, spans = [0] + [1] * (len(ids) - 1), []
            else:
                ids, sup, spans = render(codec, e)
            if len(ids) > max_len:
                dropped[e['family']] += 1
                continue
            if max(ids) >= 65536:
                raise ValueError('id does not fit u16')
            sup_ph = sum(1 for t, s in zip(ids, sup) if s and t in banned)
            if sup_ph:
                stats['supervised_placeholder_tokens'] += sup_ph
            c = copy_check(codec, ids, spans, e) if spans else None
            if c is not None:
                copy['answers'] += 1
                copy['rendered'] += c['rendered']
                copy['copyable'] += c['copyable']
                copy['with_space'] += c.get('with_space', False)
            for _ in range(copies - 1):            # extra copies from --family-weights > 1
                np.asarray(ids, dtype='<u2').tofile(toks); np.asarray(sup, dtype='u1').tofile(masks)
                index.append((off, len(ids))); off += len(ids)
                stats['episodes'] += 1; stats['tokens'] += len(ids); stats['supervised'] += int(sum(sup))
                fam_tokens[e['family']] += len(ids); fam_sup[e['family']] += int(sum(sup))
            np.asarray(ids, dtype='<u2').tofile(toks)
            np.asarray(sup, dtype='u1').tofile(masks)
            index.append((off, len(ids)))
            off += len(ids)
            n_sup = int(sum(sup))
            meta.write(json.dumps(dict(id=e['id'], family=e['family'], tokens=len(ids), supervised=n_sup)) + '\n')
            stats['episodes'] += 1
            stats['tokens'] += len(ids)
            stats['supervised'] += n_sup
            fam_tokens[e['family']] += len(ids)
            fam_sup[e['family']] += n_sup
            lens[1 << (len(ids) - 1).bit_length()] += 1
    if replay and replay_share > 0:
        # plain-prose next-token episodes: [BOS] text [EOS], every token after BOS supervised
        want = int(stats['tokens'] * replay_share / (1 - replay_share))
        got = 0
        for r in replay_paragraphs(replay, max_len):
            if got >= want:
                break
            ids = [codec.bos_id] + codec.text_ids(r['text'])[:max_len - 2] + [codec.eos_id]
            sup = [0] + [1] * (len(ids) - 1)
            np.asarray(ids, dtype='<u2').tofile(toks)
            np.asarray(sup, dtype='u1').tofile(masks)
            index.append((off, len(ids)))
            off += len(ids)
            got += len(ids)
            meta.write(json.dumps(dict(id='replay-' + r['title'][:60], family='prose_replay', tokens=len(ids), supervised=len(ids) - 1)) + '\n')
            stats['replay_episodes'] += 1
            stats['replay_tokens'] += len(ids)
            fam_tokens['prose_replay'] += len(ids)
            fam_sup['prose_replay'] += len(ids) - 1
        stats['tokens'] += got
        stats['supervised'] += stats['replay_tokens'] - stats['replay_episodes']
        stats['episodes'] += stats['replay_episodes']
    toks.close(); masks.close(); meta.close()
    np.asarray(index, dtype='<i8').tofile(out / 'index.i64')
    summary = dict(episodes_file=str(episodes), episodes_sha256=sha256(episodes), tokenizer=str(tok),
                   tokenizer_sha256=sha256(tok), vocab=len(sp), max_len=max_len, **stats,
                   dropped_over_max_len=dict(dropped), excluded_families=sorted(exclude),
                   family_weights=family_weights or {}, drop_traces=drop_traces, reply_format=reply_format, length_buckets_pow2=dict(sorted(lens.items())),
                   family_tokens=dict(fam_tokens), family_supervised_tokens=dict(fam_sup),
                   answer_copyability=dict(copy, copyable_rate=round(copy['copyable'] / max(1, copy['answers']), 4),
                                           rendered_rate=round(copy['rendered'] / max(1, copy['answers']), 4)),
                   text_wrapper=str(wrapper) if wrapper else None, text_wrapper_sha256=sha256(wrapper) if wrapper else None,
                   banned_placeholder_ids=len(banned), banned_placeholder_sample=[sp.id_to_piece(i) for i in sorted(banned)[:12]])
    (out / 'encode.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def merge(parts, out):
    """Concatenate encoded pieces (same tokenizer and wrapper) into one training set. Families and
    token counts are summed (pieces encoded separately can be weighted by repeating them)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sums = [json.loads((Path(p) / 'encode.json').read_text()) for p in parts]
    for k in ('tokenizer_sha256', 'text_wrapper_sha256', 'max_len'):
        if len({str(x.get(k)) for x in sums}) != 1:
            raise SystemExit(f'cannot merge: {k} differs between parts')
    off = 0
    idx = []
    with open(out / 'tokens.u16', 'wb') as ft, open(out / 'mask.u8', 'wb') as fm, open(out / 'meta.jsonl', 'w') as fmeta:
        for p in parts:
            p = Path(p)
            ft.write((p / 'tokens.u16').read_bytes())
            fm.write((p / 'mask.u8').read_bytes())
            ix = np.fromfile(p / 'index.i64', dtype='<i8').reshape(-1, 2)
            ix[:, 0] += off
            idx.append(ix)
            off += (p / 'tokens.u16').stat().st_size // 2
            fmeta.write((p / 'meta.jsonl').read_text())
    np.concatenate(idx).astype('<i8').tofile(out / 'index.i64')
    tot = Counter()
    ft_, fs_ = Counter(), Counter()
    for x in sums:
        for k in ('episodes', 'tokens', 'supervised', 'replay_episodes', 'replay_tokens'):
            tot[k] += x.get(k, 0)
        ft_.update(x.get('family_tokens', {}))
        fs_.update(x.get('family_supervised_tokens', {}))
    summary = dict(merged_from=[str(p) for p in parts], tokenizer=sums[0]['tokenizer'], tokenizer_sha256=sums[0]['tokenizer_sha256'],
                   text_wrapper=sums[0].get('text_wrapper'), text_wrapper_sha256=sums[0].get('text_wrapper_sha256'),
                   max_len=sums[0]['max_len'], vocab=sums[0].get('vocab'), **tot, family_tokens=dict(ft_), family_supervised_tokens=dict(fs_),
                   supervised_share={k: round(v / max(1, tot['supervised']), 4) for k, v in sorted(fs_.items(), key=lambda kv: -kv[1])},
                   parts=[{k: x.get(k) for k in ('episodes', 'tokens', 'supervised', 'episodes_sha256', 'answer_copyability')} for x in sums])
    # sft_run records data_episodes_sha256: for a merge, the hash of the parts' hashes in order
    summary['episodes_sha256'] = hashlib.sha256('\n'.join(str(x.get('episodes_sha256')) for x in sums).encode()).hexdigest()
    assert off == tot['tokens'], (off, tot['tokens'])
    (out / 'encode.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit-rehearsal-tokenizer')
    f.add_argument('--texts', required=True)
    f.add_argument('--out', required=True)
    f.add_argument('--vocab', type=int, default=16384)
    e = sub.add_parser('encode')
    mg = sub.add_parser('merge', help='concatenate encoded pieces')
    mg.add_argument('--parts', nargs='+', required=True)
    mg.add_argument('--out', required=True)
    e.add_argument('--episodes', required=True)
    e.add_argument('--tokenizer', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--max-len', type=int, default=16384)
    e.add_argument('--placeholder-readme', default=None)
    e.add_argument('--replay', default=None, help='JSONL of train-split prose paragraphs (created if missing)')
    e.add_argument('--replay-share', type=float, default=0.0, help='share of total tokens given to plain-prose replay, e.g. 0.06')
    e.add_argument('--family-weights', default=None, help='JSON {family: multiplier}; <1 subsamples, >1 repeats (deterministic)')
    e.add_argument('--drop-traces', choices=['none', 'search', 'all'], default='none', help='strip reasoning traces at encode time')
    e.add_argument('--reply-format', choices=['standalone', 'short'], default='standalone', help="short = the stored plain 'Value [n].' variant")
    e.add_argument('--exclude-families', default='', help='comma list, e.g. long_context for a 2,048-context base')
    e.add_argument('--text-wrapper', default=None, help="tokenizer text wrapper module (typed_tokenizer.py); MUST match inference")
    a = p.parse_args()
    if a.cmd == 'fit-rehearsal-tokenizer':
        print(fit_rehearsal_tokenizer(a.texts, a.out, a.vocab))
    elif a.cmd == 'merge':
        s = merge(a.parts, a.out)
        print(json.dumps({k: s[k] for k in ('episodes', 'tokens', 'supervised', 'supervised_share')}, indent=1))
    else:
        s = encode(a.episodes, a.tokenizer, a.out, a.max_len, a.placeholder_readme, a.text_wrapper, tuple(f for f in a.exclude_families.split(',') if f),
                   a.replay, a.replay_share, json.loads(a.family_weights) if a.family_weights else None, a.drop_traces, a.reply_format)
        print(json.dumps({k: s[k] for k in ('episodes', 'tokens', 'supervised', 'answer_copyability', 'dropped_over_max_len')}, indent=1))


if __name__ == '__main__':
    main()
