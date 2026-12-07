"""Typed, document-scoped redaction of real-world facts for language-model pretraining.

The goal is a corpus that teaches English, reasoning and reading from context while
giving the model nothing stable to memorize about real people, places, organizations,
dates or quantities.  Each document ("namespace segment") is rewritten so that:

* every detected name, place, organization, group, event, work, date, specific
  quantity, citation or URL becomes a typed placeholder, e.g. ``<|PER|><|id_017|>``;
* the same referent gets the same placeholder everywhere in that segment, and the
  mapping is drawn from a fresh pseudo-random permutation for every segment, so
  placeholders carry no information across documents;
* person names are pseudonymized **per name word** (given name, surname and initials
  each get their own ID).  This reproduces exactly the coreference structure the
  original text exposes: "Elizabeth Bennet", "Miss Bennet", "Elizabeth" and
  "Mr. Bennet" share IDs where they share words, and nowhere else.  No clustering
  guesswork can merge two people who do not share a written name;
* IDs are allocated *causally*: an entity receives its ID at its first mention, in
  reading order, and the decision never depends on whether it is mentioned again;
* IDs are never reused inside a live segment.  If a segment needs more distinct IDs
  of one type than the budget (``ID_BUDGET``), :func:`redact_document` splits it at a
  paragraph boundary and redacts each half with its own namespace.  The overflow is
  logged in the segment statistics; nothing is wrapped by modulo;
* math, code, and protected literals (the model's identity strings) are never
  touched.

A minority of documents can instead be rendered in ``natural`` mode, where each name
word is replaced by an invented, natural-looking word (consistently within the
segment) and digits by random digits of the same shape.  These teach the model to
copy real-looking multi-token names from context while carrying no real facts.

Placeholders are stored in text as Unicode private-use characters
(``TYPE_BASE + type_index`` and ``ID_BASE + id``) so a redacted document is a plain
string; :mod:`typed_corpus_tokenizer` maps those characters to reserved control
pieces.  Private-use characters present in source text are replaced with U+FFFD
before redaction, so literal input can never produce a placeholder.

The entity detector is spaCy's ``en_core_web_sm`` named-entity recognizer plus
deterministic regular expressions for URLs, citations, years, money, percentages
and quantities, followed by document-wide propagation of detected names (so a name
the tagger misses in one sentence is still caught if it was found elsewhere).  It
runs on CPU and is deterministic on Linux and macOS.

Public API: :func:`redact_document`, :func:`render_readable`, constants below.
"""
from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Placeholder inventory
# --------------------------------------------------------------------------------------

TYPES = ('PER', 'ORG', 'LOC', 'GRP', 'EVT', 'WRK', 'DATE', 'NUM', 'CITE', 'URL')
ID_BUDGET = 512                     # distinct IDs per type per segment
MARKER_CHAR = '\uf0ff'              # document marker: "this document is redacted"
TYPE_BASE = 0xF000                  # chr(TYPE_BASE + i) = type token TYPES[i]
ID_BASE = 0xF100                    # chr(ID_BASE + k)   = id token k
PUA_RE = re.compile('[\ue000-\uf8ff]')
TYPE_INDEX = {t: i for i, t in enumerate(TYPES)}

MARKER_PIECE = '<|redacted|>'
TYPE_PIECES = tuple(f'<|{t}|>' for t in TYPES)
ID_PIECES = tuple(f'<|id_{k:03d}|>' for k in range(ID_BUDGET))
PLACEHOLDER_PIECES = (MARKER_PIECE,) + TYPE_PIECES + ID_PIECES

# Strings that must never be rewritten (the model's own identity, kept verbatim).
PROTECTED_LITERALS = ('Kenchi 2', 'Kenchi', 'Rex Hall', 'rexmhall09')

SPACY_LABEL_TO_TYPE = {
    'PERSON': 'PER', 'ORG': 'ORG', 'GPE': 'LOC', 'LOC': 'LOC', 'FAC': 'LOC',
    'NORP': 'GRP', 'EVENT': 'EVT', 'WORK_OF_ART': 'WRK', 'LAW': 'WRK', 'PRODUCT': 'WRK',
    'DATE': 'DATE', 'MONEY': 'NUM', 'PERCENT': 'NUM', 'QUANTITY': 'NUM',
}
NAME_TYPES = {'PER', 'ORG', 'LOC', 'GRP', 'EVT', 'WRK'}

HONORIFICS = {
    'mr', 'mrs', 'ms', 'miss', 'dr', 'prof', 'professor', 'sir', 'lady', 'lord', 'madam',
    'madame', 'mme', 'mlle', 'monsieur', 'herr', 'frau', 'rev', 'reverend', 'father',
    'mother', 'sister', 'brother', 'uncle', 'aunt', 'captain', 'capt', 'colonel', 'col',
    'general', 'gen', 'major', 'lieutenant', 'lt', 'sergeant', 'sgt', 'admiral', 'king',
    'queen', 'prince', 'princess', 'duke', 'duchess', 'count', 'countess', 'baron',
    'judge', 'justice', 'senator', 'president', 'governor', 'mister', 'master', 'st',
    'saint', 'pope', 'emperor', 'empress', 'chief', 'officer', 'detective', 'inspector',
    'doctor', 'dame', 'esq', 'jr', 'sr', 'hon', 'honorable', 'mayor', 'bishop',
}
LEADING_TRIM = {'the', 'a', 'an', 'this', 'that', 'these', 'those', 'his', 'her', 'their',
                'our', 'my', 'your', 'its'}
# Capitalized words that NER often tags but which are not facts about the world.
NEVER_ENTITY = {
    'god', 'lord', 'heaven', 'hell', 'providence', 'christ', 'jesus', 'satan', 'devil',
    'court', 'courts', 'plaintiff', 'plaintiffs', 'defendant', 'defendants', 'appellant',
    'appellants', 'appellee', 'appellees', 'petitioner', 'respondent', 'debtor', 'creditor',
    'state', 'government', 'congress', 'legislature', 'board', 'commission', 'committee',
    'trustee', 'jury', 'agency', 'department', 'claimant', 'amended', 'claim', 'plan',
    'english', 'french', 'latin', 'greek', 'german', 'spanish', 'italian',  # languages
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
    'christmas', 'easter', 'today', 'tonight', 'yesterday', 'tomorrow',
    'chapter', 'section', 'part', 'book', 'volume', 'table', 'figure', 'appendix',
}
STRUCTURAL_LABELS = (
    r'eq|eqs|equation|equations|theorem|theorems|lemma|lemmas|proposition|corollary|remark|'
    r'definition|proof|axiom|conjecture|section|sections|sec|chapter|chapters|ch|part|parts|'
    r'table|tables|figure|figures|fig|figs|appendix|algorithm|step|steps|case|cases|example|'
    r'examples|exercise|exercises|problem|problems|page|pages|p|pp|vol|volume|line|lines|'
    r'note|notes|item|rule|rules|article|art|clause|paragraph|para|verse|psalm|act|scene|'
    r'canto|book|no|number|footnote|ref|unit|module|lesson|question|q|level|grade|stage|'
    r'phase|round|room|apartment|apt|suite|floor|class|group|type|version|v|row|column|col'
)
STRUCT_WORD_RE = re.compile(r'(?i)(?:%s)\.?(?:\s|$)' % STRUCTURAL_LABELS)
STRUCT_BEFORE_NUM = re.compile(r'(?i)\b(?:%s)\.?\s*[(\[]?$' % STRUCTURAL_LABELS)

# Units that make a number a "specific quantity" worth redacting.  Cooking and
# small everyday counts are left alone on purpose.
QUANTITY_UNITS = (
    r'miles?|mi|kilometers?|kilometres?|kilomètres?|km|meters?|metres?|mètres?|m|feet|foot|ft|yards?|yd|inches|'
    r'mg|ml|cm|mm|kHz|MHz|GHz|Hz|kW|MW|GW|kWh|'
    r'acres?|hectares?|ha|tons?|tonnes?|kilograms?|kg|pounds?|lbs?|grams?|g|ounces?|oz|'
    r'gallons?|liters?|litres?|barrels?|bushels?|degrees?|°[cf]?|mph|knots?|leagues?|'
    r'square\s+miles?|sq\.?\s*mi|inhabitants|residents|people|persons|men|soldiers|troops|'
    r'votes|voters|workers|employees|students|members|copies|casualties|deaths|years?\s+old|'
    r'year-old|dollars|cents|pounds\s+sterling|francs|marks|rupees|yen|euros?|shillings|'
    r'guineas|crowns|ducats|florins|livres|rubles|million|billion|thousand|hundred'
)

URL_RE = re.compile(r'\b(?:https?://|www\.)[^\s<>()\[\]{}"\']+|\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:com|org|net|edu|gov|int|io|co\.uk|ac\.uk)\b(?:/[^\s<>()"\']*)?', re.I)
EMAIL_RE = re.compile(r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b')
BRACKET_CITE_RE = re.compile(r'\[(?:[A-Z][A-Za-z+]{1,6}\d{2,4}[a-z]?)(?:\s*[,;]\s*[A-Z][A-Za-z+]{1,6}\d{2,4}[a-z]?)*\]')
ETAL_RE = re.compile(r"\b[A-Z][a-zA-Z'\-]+(?:\s+(?:and|&)\s+[A-Z][a-zA-Z'\-]+)?\s+et\s+al\.?(?:\s*\(\d{4}[a-z]?\)|,?\s+\d{4}[a-z]?)?")
AUTHOR_YEAR_RE = re.compile(r"\(([A-Z][a-zA-Z'\-]+(?:\s+(?:and|&)\s+[A-Z][a-zA-Z'\-]+)?(?:\s+et\s+al\.)?,?\s+\d{4}[a-z]?(?:[;,]\s*[A-Z][a-zA-Z'\-]+(?:\s+(?:and|&)\s+[A-Z][a-zA-Z'\-]+)?(?:\s+et\s+al\.)?,?\s+\d{4}[a-z]?)*)\)")
REPORTER_RE = re.compile(r'\b\d{1,4}\s+(?:U\.\s?S\.|S\.\s?Ct\.|L\.\s?Ed\.(?:\s?2d)?|F\.(?:\s?(?:2d|3d|4th))?|F\.\s?Supp\.(?:\s?(?:2d|3d))?|[A-Z][a-z]*\.(?:\s?[A-Z][a-z]*\.)*\s?(?:2d|3d)?|[A-Z]\.[A-Z]\.(?:2d|3d)?)\s+\d{1,5}\b(?:,\s*\d{1,5})?(?:\s*\([^)]{0,40}\d{4}\))?')
STATUTE_RE = re.compile(r'\b\d{1,3}\s+(?:U\.\s?S\.\s?C\.|C\.\s?F\.\s?R\.|Pa\.\s?C\.\s?S\.)\s*(?:§+\s*)?[\d.()a-z-]+')
DASHED_NAME_RE = re.compile(r'\b[A-Z](?:-{2,}|—{1,}|_{2,})(?=[\s.,;:!?])')
YEAR_RE = re.compile(r'(?<![\w.$£€/-])(1[0-9]{3}|20[0-9]{2})(?:s|\'s)?(?![\w%/])')
MONEY_RE = re.compile(r'(?:[$£€¥]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|thousand|[mbk]n?)\b)?)|(?:\b\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b|per\s+cent\b))')
QTY_RE = re.compile(r'\b\d[\d,]*(?:\.\d+)?(?:\s|-)(?:%s)\b' % QUANTITY_UNITS, re.I)
BIGNUM_RE = re.compile(r'(?<![\w.$£€/-])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w%])|(?<![\w.$£€/-])\d{4,}(?:\.\d+)?(?![\w%])|(?<![\w.$£€/\d-])\d+\.\d+(?![\w%.])')

REDACTOR_VERSION = 'typed-redact-v4'

# ---- v4 additions (from a held-out audit of earlier output) --------------------------
# Spelled-out quantities with a measurement or money unit ("thirty-four acres").
NUMWORD = (r'(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|'
           r'fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|'
           r'ninety|hundred|thousand|million|billion|half|a|an|and|dozen|score)(?:[\s-]+))+')
MEASURE_UNITS = (r'miles?|kilometers?|kilometres?|kilomètres?|metres?|meters?|feet|foot|yards?|inches|'
                 r'leagues?|fathoms?|acres?|hectares?|tons?|tonnes?|pounds?|ounces?|grains?|gallons?|'
                 r'pints?|quarts?|bushels?|barrels?|hogsheads?|quintals?|degrees?|knots?|dollars?|cents?|'
                 r'shillings?|pence|pennies|sixpences?|farthings?|guineas?|sovereigns?|crowns?|francs?|'
                 r'livres?|ducats?|florins?|rupees?|roubles?|rubles?|piastres?|piasters?|pesos?|'
                 r'square\s+miles?|per\s+cent|percent')
SPELLED_QTY_RE = re.compile(r'(?i)(?<![\w-])(?:%s)(?:%s)\b(?:\s+(?:per|an|a)\s+(?:acre|head|annum|year|day|week|month|hour|ton|pound|mile))?' % (NUMWORD, MEASURE_UNITS))
ROMAN_YEAR_RE = re.compile(r'\b(M{1,2}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))\b')
OLD_MONEY_RE = re.compile(r'(?:£\s?\d[\d,]*(?:\s?\d{1,2}s\.)?(?:\s?\d{1,2}d\.)?)|\b\d{1,4}\s?[lsd]\.(?=[\s,;)]|$)(?:\s?\d{1,2}\s?[sd]\.)*')
CLOCK_RE = re.compile(r"(?i)\b\d{1,2}(?::\d{2})?\s?(?:a\.\s?m\.|p\.\s?m\.|am\b|pm\b|o'clock)|\bnoon\s+to\s+\d{1,2}(?::\d{2})?\s?(?:a\.\s?m\.|p\.\s?m\.)")
HANDLE_RE = re.compile(r'(?<![\w@.])@[A-Za-z0-9_]{2,30}\b')
REF_AUTHOR_RE = re.compile(r"\b([A-Z][a-z\u00c0-\u024f][A-Za-z\u00c0-\u024f'\-]+)\s([A-Z]{1,3})(?=[,.;:]|\s(?:and|&)\s)")
# Chemical formulas and ion notation (Ca++, H2O, SO4^2-, Fe3+) and tokens carrying math
# characters are never names.
CHEM_RE = re.compile(r'(?<![\w])(?:[A-Z][a-z]?\d*){1,6}(?:\^?\d*[+\-−]{1,3}|\d+)(?![\w\-\u2014\u2212])')
MATHCHAR_TOKEN_RE = re.compile(r'\S*[=^_\\<>∑∫∂±×÷≤≥≈→∞]\S*')
# A capitalized acronym defined in the text from a lowercase phrase is a defined term.
DEFINED_ACRONYM_RE = re.compile(r'\b((?:[a-z][a-z\-]+\s+){1,6}[a-z][a-z\-]+)\s*\(([A-Z][A-Za-z]{1,9})\)')
# Eponymous technical terms ("Riccati equation", "Gaussian noise") stay.
TECH_NOUNS = frozenset(
    'equation equations distribution distributions process processes function functions method methods '
    'theorem theorems lemma model models algorithm algorithms law laws effect effects transform transforms '
    'series number numbers matrix matrices space spaces test tests inequality inequalities constant constants '
    'principle principles operator operators integral integrals polynomial polynomials problem problems '
    'conjecture criterion condition conditions formula formulas formulae curve curves scale scales index '
    'indices coefficient coefficients estimator filter filters kernel kernels network networks noise variable '
    'variables norm norms measure measures equilibrium paradox hypothesis rule rules approximation expansion '
    'term terms reaction reactions cycle cycles syndrome disease diseases'.split())
KINSHIP_ROLE = frozenset(
    'grandmother grandfather grandma grandpa granny gran mother father mama mamma papa pa ma mum mom dad daddy '
    'mummy aunt auntie uncle cousin sister brother son daughter wife husband nurse doctor captain master '
    'mistress madam sir lady lord nanny baby child children boy girl friend teacher professor judge colonel '
    'general major sergeant governor king queen prince princess duke duchess bishop sweetheart darling dear '
    'face nature time love death fate fortune heaven'.split())
HEADING_NUM_RE = re.compile(r'^\s*(?:[A-Z]?\d+(?:\.\d+)*[.:)]?|[IVXLCDM]+[.:)])(?:\s|$)')
ROMAN_ONLY_RE = re.compile(r'^(?:[IVXLCDM]+\.?)$')
SMALL_DECIMAL_RE = re.compile(r'^\d{1,2}\.\d{1,2}$')
SECTION_CONTEXT_RE = re.compile(r'(?i)(?:\b(?:sections?|chapters?|eqs?|equations?|figures?|figs?|tables?|parts?|units?|lessons?|steps?)\b|\u00a7)')


def _title_case_line(line: str) -> bool:
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", line)
    return len(words) >= 2 and sum(w[0].isupper() for w in words) >= 0.6 * len(words)


def _heading_like(para: str) -> bool:
    """Short line without sentence-final punctuation: a title, heading or caption."""
    return len(para) <= 120 and '\n' not in para and not re.search(r'[.!?]["”’)]?\s*$', para)


ELEMENTS = frozenset(
    'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y '
    'Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re '
    'Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr'.split())


def _all_elements(tok: str) -> bool:
    syms = re.findall(r'[A-Z][a-z]?', tok)
    return bool(syms) and all(x in ELEMENTS for x in syms)


def technical_protected(para: str) -> list:
    """Spans never rewritten for technical reasons: chemical/ion notation, math tokens."""
    out = [(m.start(), m.end()) for m in CHEM_RE.finditer(para)
           if re.search(r'\d|[+\-\u2212]', m.group(0)) and _all_elements(m.group(0))]
    out += [(m.start(), m.end()) for m in MATHCHAR_TOKEN_RE.finditer(para)]
    return out


def defined_acronyms(text: str) -> set:
    """Acronyms the text defines from a lowercase phrase ('corporate social responsibility (CSR)')."""
    found = set()
    for m in DEFINED_ACRONYM_RE.finditer(text):
        words = [w for w in re.split(r'[\s\-]+', m.group(1))
                 if w and w not in ('of', 'and', 'the', 'for', 'in', 'on', 'to', 'a')]
        acr = m.group(2)
        core = acr[:-1] if acr.endswith('s') and len(acr) > 2 else acr
        initials = ''.join(w[0] for w in words).upper()
        if len(core) >= 2 and initials.endswith(core.upper()):
            found.update({acr, core})
    return found


# Protected regions: math, code, protected literals.
MATH_RES = (
    re.compile(r'\$\$.+?\$\$', re.S),
    # inline TeX: the opener must not look like currency ("$4.2 million"), the closer
    # must hug its content and not be followed by a digit.
    re.compile(r'(?<![\\$\w])\$(?=[^\s\d$]|\d[^\s$]*[=+\-^_\\<>])[^$\n]{1,400}?(?<=\S)\$(?![\d$])'),
    re.compile(r'\\\[.+?\\\]', re.S), re.compile(r'\\\(.+?\\\)', re.S),
    re.compile(r'\\begin\{(equation|align|gather|multline|eqnarray|array|tabular|verbatim|lstlisting)\*?\}.+?\\end\{\1\*?\}', re.S),
)
CODE_FENCE_RE = re.compile(r'```.*?```|`[^`\n]{1,200}`', re.S)
LITERAL_RES = tuple(re.compile(r'(?<!\w)' + re.escape(s) + r'(?!\w)') for s in PROTECTED_LITERALS)
CODE_LINE_RE = re.compile(r'^\s*(?:def |class |import |from \w+ import|for .+:\s*$|if .+:\s*$|return\b|#include|int |void |public |private |function\b|var |let |const )|[;{}]\s*$|=>|==|!=|\+=|::')

SENT_END_RE = re.compile(r'[.!?:;"\u201d\u2019)\]]\s*$|^\s*$')
WORD_RE = re.compile(r"[A-Za-z\u00c0-\u024f][A-Za-z\u00c0-\u024f'\u2019\-]*\.?")


class _Shift:
    """A regex match re-based to absolute positions (for windowed searches)."""

    def __init__(self, m, lo):
        self._m, self._lo = m, lo

    def group(self, i=0):
        return self._m.group(i)

    def start(self, i=0):
        return self._m.start(i) + self._lo


class IdBudgetExceeded(Exception):
    """A segment needs more than ID_BUDGET distinct IDs of one type."""


@dataclass
class Span:
    start: int
    end: int
    type: str
    source: str            # 'ner' | 'regex' | 'propagated'
    text: str = ''


@dataclass
class Segment:
    """One redaction namespace: the output unit of :func:`redact_document`."""
    doc_id: str
    index: int
    mode: str                                   # 'placeholder' | 'natural'
    text: str                                   # redacted text (paragraphs joined by \n\n)
    mentions: list = field(default_factory=list)  # natural mode: [start, end, key] char spans
    stats: dict = field(default_factory=dict)
    source_spans: list = field(default_factory=list)  # (paragraph, start, end, type) in the input


# --------------------------------------------------------------------------------------
# Text normalization and paragraphing
# --------------------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """NFC, unify newlines, remove private-use characters (reserved for placeholders)."""
    text = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n'))
    return PUA_RE.sub('\ufffd', text)


def split_paragraphs(text: str) -> list[str]:
    """Blank-line separated paragraphs, with hard line wraps inside prose joined."""
    paras = []
    for block in re.split(r'\n\s*\n', text):
        block = block.strip('\n')
        if not block.strip():
            continue
        lines = block.split('\n')
        # Keep line structure for verse, lists, tables and code; rejoin wrapped prose.
        if len(lines) > 1 and _looks_wrapped_prose(lines):
            block = ' '.join(l.strip() for l in lines)
        paras.append(block.rstrip())
    return paras


def _looks_wrapped_prose(lines: list[str]) -> bool:
    lens = [len(l) for l in lines[:-1]]
    if not lens:
        return False
    long_lines = sum(1 for n in lens if n >= 50)
    if long_lines < 0.7 * len(lens):
        return False
    if any(CODE_LINE_RE.search(l) for l in lines):
        return False
    return not any(l.lstrip().startswith(('-', '*', '•', '|')) for l in lines[1:])


def protected_mask(para: str) -> list[tuple[int, int]]:
    spans = []
    for rx in MATH_RES + (CODE_FENCE_RE,) + LITERAL_RES:
        spans.extend((m.start(), m.end()) for m in rx.finditer(para))
    # Whole code-looking multi-line paragraphs are protected.
    lines = para.split('\n')
    if len(lines) >= 2 and sum(bool(CODE_LINE_RE.search(l)) for l in lines) >= max(2, len(lines) // 3):
        spans.append((0, len(para)))
    return spans


def _overlaps(a0, a1, spans):
    return any(a0 < b1 and b0 < a1 for b0, b1 in spans)


# --------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------

def regex_spans(para: str) -> list[Span]:
    out = []
    heading = _heading_like(para)
    hnum = HEADING_NUM_RE.match(para)
    head_end = hnum.end() if hnum else 0

    def structural(m):
        if m.start() < head_end:
            return True                         # "15.2 Ethics", "XVIII." heading labels
        return bool(STRUCT_BEFORE_NUM.search(para[max(0, m.start() - 40):m.start()]))

    for rx, t in ((URL_RE, 'URL'), (EMAIL_RE, 'URL'), (HANDLE_RE, 'URL'), (BRACKET_CITE_RE, 'CITE'),
                  (REPORTER_RE, 'CITE'), (STATUTE_RE, 'CITE'), (ETAL_RE, 'CITE')):
        for m in rx.finditer(para):
            out.append(Span(m.start(), m.end(), t, 'regex'))
    for m in AUTHOR_YEAR_RE.finditer(para):
        out.append(Span(m.start(1), m.end(1), 'CITE', 'regex'))
    for m in DASHED_NAME_RE.finditer(para):
        out.append(Span(m.start(), m.end(), 'PER', 'regex'))
    # reference-list / byline author forms ("Suvisaari J, Qi WG.") when the paragraph
    # looks like a reference or credit line
    refs = list(REF_AUTHOR_RE.finditer(para))
    if len(refs) >= 2 or (refs and re.search(r'(1[5-9]\d\d|20\d\d)\b|et al', para)):
        for m in refs:
            if m.group(2) not in ('I', 'A'):
                out.append(Span(m.start(), m.end(), 'PER', 'regex'))
    for rx in (MONEY_RE, OLD_MONEY_RE, CLOCK_RE, SPELLED_QTY_RE):
        for m in rx.finditer(para):
            if not structural(m):
                out.append(Span(m.start(), m.end(), 'NUM', 'regex'))
    for m in QTY_RE.finditer(para):
        if not structural(m):
            out.append(Span(m.start(), m.end(), 'NUM', 'regex'))
    for m in YEAR_RE.finditer(para):
        if not structural(m):
            out.append(Span(m.start(), m.end(), 'DATE', 'regex'))
    if not heading:
        for m in ROMAN_YEAR_RE.finditer(para):
            if len(m.group(1)) >= 4 and 1000 <= _roman_value(m.group(1)) <= 2099 and not structural(m):
                out.append(Span(m.start(1), m.end(1), 'DATE', 'regex'))
    for m in BIGNUM_RE.finditer(para):
        if structural(m) or (SMALL_DECIMAL_RE.match(m.group(0)) and SECTION_CONTEXT_RE.search(para[max(0, m.start() - 30):m.start()])):
            continue                            # "sections 4.3 and 4.2": section numbers stay
        out.append(Span(m.start(), m.end(), 'NUM', 'regex'))
    return out


def _roman_value(r: str) -> int:
    vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
    total = 0
    for a, b in zip(r, r[1:] + ' '):
        v = vals[a]
        total += -v if b != ' ' and vals.get(b, 0) > v else v
    return total


def _trim_name_span(para, s, e, typ):
    """Trim determiners, honorifics, possessives and punctuation from a name span."""
    text = para[s:e]
    cut = re.search(r'\s*[(\[]', text)
    if cut and cut.start() > 0:
        e = s + cut.start()
        text = para[s:e]
    # trailing possessive / punctuation
    m = re.search(r"(?:['\u2019]s?|[.,;:!?)\]\"\u201d\u2019-])+$", text)
    if m and m.start() > 0:
        keep_dot = typ == 'PER' and re.search(r'\b[A-Z]\.$', text)  # initial "J."
        if not keep_dot:
            e = s + m.start()
            text = para[s:e]
    while True:
        m = re.match(r"([A-Za-z]+)\.?\s+", text)
        if not m:
            break
        w = m.group(1).lower()
        if w in LEADING_TRIM or (typ == 'PER' and w in HONORIFICS):
            s += m.end()
            text = para[s:e]
        else:
            break
    while text and text[0] in '"\'\u201c\u2018([':
        s += 1
        text = para[s:e]
    return s, e


ABBREVS = {'v', 'vs', 'st', 'mt', 'no', 'co', 'inc', 'ltd', 'jr', 'sr', 'bros', 'corp', 'univ', 'dept', 'ft'}


def _boundary_cut(para, s, e):
    """End a name span at a sentence or line boundary inside it (v4)."""
    text = para[s:e]
    for m in re.finditer(r'\n|[!?:;]\s|\.\s', text):
        if m.group(0).startswith('.'):
            prev = re.search(r'(\S+)$', text[:m.start()])
            nxt_ch = text[m.end():m.end() + 1]
            if prev and (prev.group(1).lower().rstrip('.') in HONORIFICS | ABBREVS
                         or re.fullmatch(r'[A-Za-z]', prev.group(1)) or nxt_ch.islower()):
                continue                        # "Mr. Smith", "J. Smith"
        return s, s + m.start()
    return s, e


def ner_spans(para: str, doc, common_words=frozenset(), lower_vocab=frozenset(), acronyms=frozenset(),
              mid_caps=frozenset()) -> list[Span]:
    out = []
    heading = _heading_like(para)
    hnum = HEADING_NUM_RE.match(para)
    head_end = hnum.end() if hnum else 0
    for ent in doc.ents:
        typ = SPACY_LABEL_TO_TYPE.get(ent.label_)
        if typ is None:
            continue
        s, e = ent.start_char, ent.end_char
        if typ in NAME_TYPES:
            # A span that runs into digits or a URL ("the World Health Organization,111https://")
            # is cut at the first digit or comma, then validated as a name.
            cut = re.search(r'[\d,;]|https?:|www\.', para[s:e])
            if cut and cut.start() > 0:
                e = s + cut.start()
            s, e = _boundary_cut(para, s, e)
            s, e = _trim_name_span(para, s, e, typ)
            ls = para.rfind('\n', 0, s) + 1
            le = para.find('\n', s)
            heading = _heading_like(para[ls:le if le >= 0 else len(para)])
            # v4: ordinary capitalized words are not names: a leading or trailing word whose
            # lowercase form is common AND that starts the sentence, is a kinship/role word,
            # or occurs in lowercase in this segment ("Grandmother", "Stays", "Face").
            while s < e:
                m = re.match(r"([A-Za-z\u00c0-\u024f'\-]+)\s*", para[s:e])
                if not m:
                    break
                w = m.group(1).casefold()
                if w in common_words and w not in mid_caps and (_sentence_initial(para, s) or w in KINSHIP_ROLE or w in lower_vocab or heading):
                    s += m.end()
                else:
                    break
            while s < e:
                m = re.search(r"\s*([A-Za-z\u00c0-\u024f'\-]+)$", para[s:e])
                if not m or m.start() == 0:
                    break
                w = m.group(1).casefold()
                if w in common_words and w not in mid_caps and (w in KINSHIP_ROLE or w in lower_vocab or heading):
                    e = s + m.start()
                else:
                    break
            text = para[s:e]
            if not text or not any(c.isupper() for c in text):
                continue                       # lower-case hits ("the poles") are not names
            words = [w.lower().strip('.') for w in text.split()]
            if all(w in NEVER_ENTITY or w in HONORIFICS for w in words):
                continue
            if not re.search(r'[A-Za-z]', text) or re.search(r'\d', text):
                continue                       # "Theorem 4.4", "Table 2" are labels, not names
            if STRUCT_WORD_RE.match(text):
                continue                       # "Eq. (8)", "Lemma", "Section"
            if all(ROMAN_ONLY_RE.match(w) for w in text.split()):
                continue                       # "XVIII" heading labels
            if any(w.strip('.,') in acronyms for w in text.split()):
                continue                       # defined technical acronym ("CSR")
            nxt = re.match(r"\s+([a-z]+)", para[e:e + 40])
            if nxt and nxt.group(1) in TECH_NOUNS:
                continue                       # eponymous term: "Riccati equation"
            if typ != 'GRP' and ' ' not in text and re.search(r'(?:ian|ean)$', text) and nxt:
                continue                       # "Gaussian noise", "Euclidean distance"
        elif typ == 'DATE':
            # Only dates that pin a point in history: a year, or a numbered day of a month.
            text = ent.text
            if not re.search(r'\b(1[0-9]{3}|20[0-9]{2})s?\b|\b\d{1,2}(st|nd|rd|th)?\s+(of\s+)?[A-Z][a-z]+|[A-Z][a-z]+\.?\s+\d{1,2}(st|nd|rd|th)?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b', text):
                continue
            if STRUCT_BEFORE_NUM.search(para[max(0, s - 40):s]) or s < head_end:
                continue
        elif typ == 'NUM':
            if not re.search(r'\d', ent.text):
                continue                       # "three", "a dozen" stay
            if STRUCT_BEFORE_NUM.search(para[max(0, s - 40):s]) or s < head_end:
                continue
            if SMALL_DECIMAL_RE.match(ent.text.strip()) and SECTION_CONTEXT_RE.search(para[max(0, s - 30):s]):
                continue
        out.append(Span(s, e, typ, 'ner'))
    return out


# --------------------------------------------------------------------------------------
# Keys: what counts as "the same referent" inside a segment
# --------------------------------------------------------------------------------------

def _casefold(s):
    return re.sub(r'\s+', ' ', s.replace('\u2019', "'")).strip().casefold()


def name_words(text: str) -> list[tuple[int, int, str]]:
    """(start, end, key) for each word of a person name; keys are case-folded words."""
    out = []
    for m in re.finditer(r"[^\s,]+", text):
        w = m.group(0)
        core = w.rstrip('.,;:')
        if not core:
            continue
        k = _casefold(core.rstrip("'"))
        if k.endswith("'s"):
            k = k[:-2]
        if not re.search(r'\w', k):
            continue
        out.append((m.start(), m.start() + len(core), k))
    return out


def span_key(typ: str, text: str) -> str:
    t = _casefold(text)
    t = re.sub(r"^(the|a|an)\s+", '', t)
    t = re.sub(r"'s$", '', t)
    if typ in ('DATE', 'NUM'):
        t = re.sub(r'\s+', '', t)
    return t


def acronym(text: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'\-]*", text) if w.lower() not in ('of', 'the', 'and', 'for', 'in', 'on', 'at', 'to', '&')]
    return ''.join(w[0] for w in words).upper() if len(words) >= 2 else ''


# --------------------------------------------------------------------------------------
# Segment redaction
# --------------------------------------------------------------------------------------

class _Allocator:
    """Causal, collision-free ID allocation with a per-segment random permutation."""

    def __init__(self, seed_bytes: bytes, budget: int = ID_BUDGET):
        self.budget = budget
        self.seed = seed_bytes
        self.perm: dict[str, list[int]] = {}
        self.assigned: dict[tuple[str, str], int] = {}
        self.used = Counter()

    def get(self, typ: str, key: str) -> tuple[int, bool]:
        k = (typ, key)
        if k in self.assigned:
            return self.assigned[k], False
        n = self.used[typ]
        if n >= self.budget:
            raise IdBudgetExceeded(typ)
        if typ not in self.perm:
            r = random.Random(hashlib.sha256(self.seed + typ.encode()).digest())
            p = list(range(self.budget))
            r.shuffle(p)
            self.perm[typ] = p
        idx = self.perm[typ][n]
        self.used[typ] += 1
        self.assigned[k] = idx
        return idx, True


_SYL_ON = ['b', 'br', 'c', 'ch', 'd', 'dr', 'f', 'g', 'gr', 'h', 'j', 'k', 'kr', 'l', 'm', 'n',
           'p', 'pr', 'r', 's', 'sh', 'st', 't', 'th', 'tr', 'v', 'w', 'z', '', '']
_SYL_NU = ['a', 'e', 'i', 'o', 'u', 'a', 'e', 'o', 'ai', 'ea', 'ie', 'ou', 'y']
_SYL_CO = ['', '', '', 'n', 'r', 'l', 's', 'th', 'nd', 'rk', 'm', 'v', 'x', 'ck', 'll', 'ss']
GENERIC_HEADS = {
    'university', 'college', 'bank', 'river', 'mount', 'mountains', 'lake', 'street', 'company',
    'church', 'hospital', 'institute', 'society', 'department', 'court', 'republic', 'kingdom',
    'empire', 'island', 'islands', 'city', 'county', 'fort', 'port', 'north', 'south', 'east',
    'west', 'new', 'royal', 'national', 'museum', 'school', 'army', 'navy', 'party', 'of', 'the',
    'and', 'for', 'association', 'council', 'house', 'hall', 'square', 'road', 'avenue', 'bay',
    'sea', 'ocean', 'valley', 'state', 'states', 'united', 'great', 'little', 'old', 'saint', 'st',
    'war', 'battle', 'treaty', 'act', 'library', 'foundation', 'press', 'journal', 'times',
}


class _NaturalNamer:
    """Invented, natural-looking replacement words, consistent per key in a segment."""

    def __init__(self, seed_bytes: bytes):
        self.r = random.Random(hashlib.sha256(seed_bytes + b'natural').digest())
        self.words: dict[str, str] = {}
        self.taken: set[str] = set()
        self.digits: dict[str, str] = {}

    def word(self, key: str, like: str) -> str:
        if key not in self.words:
            for _ in range(100):
                n = self.r.choice((2, 2, 2, 3, 3))
                w = ''.join(self.r.choice(_SYL_ON) + self.r.choice(_SYL_NU) for _ in range(n)) + self.r.choice(_SYL_CO)
                if 3 <= len(w) <= 11 and w not in self.taken:
                    break
            self.taken.add(w)
            self.words[key] = w
        w = self.words[key]
        if like.isupper() and len(like) > 1:
            return w.upper()
        if len(like) <= 2 and like[:1].isupper():      # initials keep their shape
            return w[0].upper() + like[1:]
        return w[:1].upper() + w[1:]

    def number(self, text: str) -> str:
        def sub(m):
            d = m.group(0)
            if d not in self.digits:
                first = self.r.choice('123456789') if d[0] != '0' else '0'
                if len(d) == 4 and d[0] in '12' and re.fullmatch(r'1[0-9]{3}|20[0-9]{2}', d):
                    first = d[0]                      # years stay year-shaped
                    rest = ''.join(self.r.choice('0123456789') for _ in range(3))
                    if first == '2':
                        rest = '0' + ''.join(self.r.choice('0123456789') for _ in range(2))
                    self.digits[d] = first + rest
                else:
                    self.digits[d] = first + ''.join(self.r.choice('0123456789') for _ in range(len(d) - 1))
            return self.digits[d]
        return re.sub(r'\d+', sub, text)


def _resolve_overlaps(spans: list[Span]) -> list[Span]:
    pri = {'regex': 0, 'ner': 1, 'propagated': 2}
    spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start), pri[s.source]))
    out = []
    last_end = -1
    for s in spans:
        if s.start >= last_end:
            out.append(s)
            last_end = s.end
        elif s.end > last_end and out and (s.end - s.start) > (out[-1].end - out[-1].start) and s.start == out[-1].start:
            out[-1] = s
            last_end = s.end
    return out


def _sentence_initial(para: str, pos: int) -> bool:
    j = pos - 1
    while j >= 0 and para[j] in ' \t"\'\u201c\u2018(-\u2014':
        j -= 1
    return j < 0 or para[j] in '.!?:\n' or para[j] == '\u201d'


def redact_segment(paras: list[str], docs: list, doc_id: str, seg_index: int, mode: str,
                   seed: int, common_words: frozenset) -> Segment:
    """Redact one namespace segment.  ``docs[i]`` is the spaCy Doc for ``paras[i]``.

    Raises :class:`IdBudgetExceeded` if the segment needs more IDs of a type than
    the budget; the caller splits the segment and retries.
    """
    seed_bytes = hashlib.sha256(f'{seed}\0{doc_id}\0{seg_index}'.encode()).digest()
    joined = '\n'.join(paras)
    lower_vocab = frozenset(re.findall(r"\b[a-z][a-z'\-]+\b", joined))
    # capitalized words seen mid-sentence somewhere in the segment: these are names here,
    # even if their lowercase form is a common word ("Rose", "Will")
    mid_caps = frozenset(m.group(1).casefold() for p in paras for line in p.split('\n') if not _title_case_line(line)
                         for m in re.finditer(r"(?<=[a-z,;] )([A-Z][a-z\u00c0-\u024f'\-]+)", line))
    defined_acr = frozenset(defined_acronyms(joined))
    acr_re = re.compile(r'(?<![\w])(?:' + '|'.join(map(re.escape, sorted(defined_acr, key=len, reverse=True))) + r')(?![\w])') if defined_acr else None
    protected = []
    for p in paras:
        prot = protected_mask(p) + technical_protected(p)
        if acr_re is not None:
            prot += [(m.start(), m.end()) for m in acr_re.finditer(p)]
        protected.append(prot)

    # ---- 1. detection -------------------------------------------------------------
    para_spans: list[list[Span]] = []
    for p, d, prot in zip(paras, docs, protected):
        sp = [s for s in ner_spans(p, d, common_words, lower_vocab, defined_acr, mid_caps) + regex_spans(p)
              if not _overlaps(s.start, s.end, prot)]
        para_spans.append(_resolve_overlaps(sp))

    # ---- 2. segment-wide type votes and the name lexicon ------------------------------
    votes: dict[str, Counter] = defaultdict(Counter)
    per_words: Counter = Counter()
    for p, spans in zip(paras, para_spans):
        for s in spans:
            if s.type in NAME_TYPES:
                votes[span_key(s.type, p[s.start:s.end])][s.type] += 1
                if s.type == 'PER':
                    for _, _, k in name_words(p[s.start:s.end]):
                        per_words[k] += 1
    span_type = {k: c.most_common(1)[0][0] for k, c in votes.items()}
    # A single word tagged as a place/org that is mostly tagged as a person word is a person.
    for k, t in list(span_type.items()):
        if t != 'PER' and ' ' not in k and per_words.get(k, 0) > sum(votes[k].values()) - votes[k]['PER']:
            span_type[k] = 'PER'

    # Surfaces to propagate: multi-word entity strings and capitalized single names.
    multi_surfaces: dict[str, str] = {}       # casefolded surface -> type
    single_names: dict[str, str] = {}         # casefolded word -> type
    acronyms: dict[str, str] = {}             # acronym -> key of long form
    for k, t in span_type.items():
        if ' ' in k:
            multi_surfaces[k] = t
            a = acronym(k)
            if len(a) >= 2 and t in ('ORG', 'GRP', 'LOC', 'EVT'):
                acronyms[a] = k
        elif len(k) > 1:
            single_names[k] = t
    for k in per_words:
        if len(k) > 1:
            single_names.setdefault(k, 'PER')

    # ---- 3. propagation -------------------------------------------------------------
    if multi_surfaces or single_names or acronyms:
        max_words = max((k.count(' ') + 1 for k in multi_surfaces), default=0)
        for i, (p, spans, prot) in enumerate(zip(paras, para_spans, protected)):
            add = []
            if multi_surfaces:
                # word n-gram dictionary lookup: linear in paragraph length
                toks = [(m.start(), m.end(), m.group(0).casefold()) for m in re.finditer(r"[\w'\u2019\-.&]+", p)]
                j = 0
                while j < len(toks):
                    hit = 0
                    for n in range(min(max_words, len(toks) - j), 1, -1):
                        key = ' '.join(t[2] for t in toks[j:j + n]).replace('\u2019', "'")
                        t = multi_surfaces.get(key) or multi_surfaces.get(key.rstrip('.'))
                        if t:
                            e = toks[j + n - 1][1]
                            if key not in multi_surfaces:
                                e -= 1
                            add.append(Span(toks[j][0], e, t, 'propagated'))
                            hit = n
                            break
                    j += hit or 1
            for m in re.finditer(r"\b[A-Z][A-Za-z\u00c0-\u024f'\u2019\-]*\b", p):
                w = m.group(0)
                k = _casefold(w)
                if k.endswith("'s"):
                    k = k[:-2]
                t = single_names.get(k)
                plural = False
                if t is None and k.endswith('s') and single_names.get(k[:-1]) == 'PER':
                    t, plural = 'PER', True       # "the Bennets" from "Bennet"
                if t is None and len(w) >= 2 and w.isupper() and w in acronyms:
                    t = span_type.get(acronyms[w])
                if t is None:
                    continue
                if k in common_words and (_sentence_initial(p, m.start()) or w.isupper()
                                          or ((k in KINSHIP_ROLE or k in lower_vocab) and k not in mid_caps)):
                    continue                    # "Will you…", "HOPE" in a heading, "Collapse" when "collapse" occurs
                if k in NEVER_ENTITY or k in HONORIFICS:
                    continue
                nx = re.match(r"\s+([a-z]+)", p[m.end():m.end() + 40])
                if nx and nx.group(1) in TECH_NOUNS:
                    continue                    # "Riccati equation" stays even if "Riccati" is a name elsewhere
                e = m.start() + len(w)
                if w.endswith(("'s", "\u2019s")):
                    e -= 2
                elif plural:
                    e -= 1
                add.append(Span(m.start(), e, t, 'propagated'))
            add = [s for s in add if not _overlaps(s.start, s.end, prot)]
            if add:
                para_spans[i] = _resolve_overlaps(spans + add)

    # ---- 3b. extend person spans over adjacent capitalized, non-common words --------
    #      ("Later Sherlock Holmes" tagged only as "Holmes" -> "Sherlock Holmes")
    for i, (p, spans) in enumerate(zip(paras, para_spans)):
        changed = False
        for s in spans:
            if s.type != 'PER':
                continue
            while True:
                lo = max(0, s.start - 60)
                m = re.search(r"([A-Z][a-z\u00c0-\u024f'\-]+)\s+$", p[lo:s.start])
                if m:
                    m = _Shift(m, lo)
                if not m or m.group(1).casefold() in common_words or m.group(1).casefold() in HONORIFICS \
                        or m.group(1).casefold() in NEVER_ENTITY or _sentence_initial(p, m.start(1)) \
                        or any(o is not s and o.start < s.start and o.end > m.start(1) for o in spans):
                    break
                s.start = m.start(1)
                changed = True
            while True:
                m = re.match(r"\s+([A-Z][a-z\u00c0-\u024f'\-]+)\b", p[s.end:s.end + 60])
                if not m:
                    break
                w = m.group(1)
                w0 = w[:-2] if w.endswith("'s") else w
                if w0.casefold() in common_words or w0.casefold() in NEVER_ENTITY or \
                        any(o is not s and o.start < s.end + m.end(1) and o.end > s.end for o in spans):
                    break
                s.end = s.end + m.start(1) + len(w0)
                changed = True
        if changed:
            para_spans[i] = _resolve_overlaps(spans)

    # ---- 3c. surname followed by initials ("Suvisaari J,") and numeric-value consistency
    num_values = set()
    for p, spans in zip(paras, para_spans):
        for s in spans:
            if s.type in ('NUM', 'DATE'):
                for v in re.findall(r'\d[\d,]*(?:\.\d+)?', p[s.start:s.end]):
                    if len(re.sub(r'\D', '', v)) >= 2:
                        num_values.add((v, s.type))
    num_re = None
    if num_values:
        alts = sorted({v for v, _ in num_values}, key=len, reverse=True)[:2000]
        num_re = re.compile(r'(?<![\w.,])(' + '|'.join(map(re.escape, alts)) + r')(?![\w]|[.,]\d)')
        vtype = {}
        for v, t in num_values:
            vtype.setdefault(v, t)
    for i, (p, spans, prot) in enumerate(zip(paras, para_spans, protected)):
        add = []
        for s in spans:
            if s.type == 'PER':
                m = re.match(r'\s([A-Z]{1,3})(?=[,.;:)])', p[s.end:s.end + 6])
                if m and m.group(1) not in ('I', 'A'):
                    s.end += m.end()
        if num_re is not None:
            hnum = HEADING_NUM_RE.match(p)
            head_end = hnum.end() if hnum else 0
            for m in num_re.finditer(p):
                if m.start() < head_end or STRUCT_BEFORE_NUM.search(p[max(0, m.start() - 40):m.start()]):
                    continue
                add.append(Span(m.start(), m.end(), vtype[m.group(1)], 'propagated'))
        add = [s for s in add if not _overlaps(s.start, s.end, prot)]
        if add:
            para_spans[i] = _resolve_overlaps(spans + add)

    ctx = {'alias': {a.casefold(): k for a, k in acronyms.items()},
           'per_words': set(per_words) | {k for k, t in single_names.items() if t == 'PER'}}

    # ---- 4. causal allocation and rendering -----------------------------------------
    alloc = _Allocator(seed_bytes)
    namer = _NaturalNamer(seed_bytes) if mode == 'natural' else None
    out_paras = []
    source_spans = [(pi, s.start, s.end, s.type) for pi, spans in enumerate(para_spans) for s in spans]
    mentions = []                 # natural mode: (start, end, key) in final text
    stats = Counter()
    offset = 0
    for p, spans in zip(paras, para_spans):
        pieces = []
        plen = 0
        cur = 0
        for s in spans:
            surf = p[s.start:s.end]
            typ = s.type
            if typ in NAME_TYPES:
                typ = span_type.get(span_key(typ, surf), typ)
            pieces.append(p[cur:s.start])
            plen += s.start - cur
            pos = offset + plen
            rendered, new_ment = _render_span(surf, typ, alloc, namer, pos, stats, ctx)
            pieces.append(rendered)
            plen += len(rendered)
            mentions.extend(new_ment)
            cur = s.end
            stats[f'spans_{typ}'] += 1
            stats[f'source_{s.source}'] += 1
        pieces.append(p[cur:])
        para_out = ''.join(pieces)
        out_paras.append(para_out)
        offset += len(para_out) + 2
    text = '\n\n'.join(out_paras)
    stats['chars_in'] = sum(len(p) for p in paras) + 2 * max(0, len(paras) - 1)
    stats['chars_out'] = len(text)
    stats['paragraphs'] = len(paras)
    for t in TYPES:
        if alloc.used[t]:
            stats[f'ids_{t}'] = alloc.used[t]
    return Segment(doc_id, seg_index, mode, text, mentions, dict(stats), source_spans)


def _render_span(surf, typ, alloc, namer, pos, stats, ctx):
    """Return (replacement text, natural-mode mention list)."""
    ment = []
    if typ in NAME_TYPES and typ != 'PER':
        k0 = span_key(typ, surf)
        if ' ' not in k0 and k0.endswith('s') and k0[:-1] in ctx['per_words']:
            # plural family name: "the Bennets" -> <PER><id(bennet)>s
            r, m2 = _render_span(surf[:-1], 'PER', alloc, namer, pos, stats, ctx)
            return r + surf[-1], m2
    if typ == 'PER':
        words = name_words(surf)
        if not words:
            return surf, ment
        if namer is None:
            ids = []
            plural = ''
            for _, _, k in words:
                idx, _ = alloc.get('PER', k)
                ids.append(chr(ID_BASE + idx))
            # plural family name: "the Bennets" -> <PER><id(Bennet)>s if "bennet" known
            out = chr(TYPE_BASE + TYPE_INDEX['PER']) + ''.join(ids) + plural
            return out, ment
        out = []
        cur = 0
        for s, e, k in words:
            alloc.get('PER', k)
            out.append(surf[cur:s])
            w = namer.word('PER:' + k, surf[s:e])
            p0 = pos + sum(len(x) for x in out)
            out.append(w)
            ment.append([p0, p0 + len(w), 'PER:' + k])
            cur = e
        out.append(surf[cur:])
        return ''.join(out), ment
    if typ in NAME_TYPES:
        key = span_key(typ, surf)
        key = ctx['alias'].get(key, key)
        if namer is None:
            idx, _ = alloc.get(typ, key)
            return chr(TYPE_BASE + TYPE_INDEX[typ]) + chr(ID_BASE + idx), ment
        alloc.get(typ, key)
        out = []
        cur = 0
        replaced = 0
        toks = list(re.finditer(r"[A-Za-z\u00c0-\u024f][A-Za-z\u00c0-\u024f'\u2019\-]*", surf))
        for m in toks:
            w = m.group(0)
            if w.lower() in GENERIC_HEADS and len(toks) > 1:
                continue
            out.append(surf[cur:m.start()])
            nw = namer.word('W:' + _casefold(w), w)
            p0 = pos + sum(len(x) for x in out)
            out.append(nw)
            ment.append([p0, p0 + len(nw), 'W:' + _casefold(w)])
            cur = m.end()
            replaced += 1
        out.append(surf[cur:])
        return ''.join(out), ment
    # DATE / NUM / CITE / URL
    key = span_key(typ, surf)
    if namer is None:
        idx, _ = alloc.get(typ, key)
        return chr(TYPE_BASE + TYPE_INDEX[typ]) + chr(ID_BASE + idx), ment
    alloc.get(typ, key)
    if typ in ('DATE', 'NUM'):
        rep = namer.number(surf)
    elif typ == 'URL':
        rep = ('https://www.' if surf.lower().startswith(('http', 'www')) else '') + namer.word('U:' + key, 'x').lower() + '.org'
    else:  # CITE
        rep = re.sub(r'[A-Z][a-z\'\-]+', lambda m: namer.word('W:' + _casefold(m.group(0)), m.group(0)), surf)
        rep = namer.number(rep)
    ment.append([pos, pos + len(rep), f'{typ}:{key}'])
    return rep, ment


# --------------------------------------------------------------------------------------
# Document entry point
# --------------------------------------------------------------------------------------

def segment_paragraphs(paras: list[str], max_chars: int) -> list[list[int]]:
    """Group paragraph indices into namespace segments of at most ``max_chars``."""
    groups, cur, n = [], [], 0
    for i, p in enumerate(paras):
        if cur and n + len(p) > max_chars:
            groups.append(cur)
            cur, n = [], 0
        cur.append(i)
        n += len(p) + 2
    if cur:
        groups.append(cur)
    return groups


def redact_document(doc_id: str, paras: list[str], nlp_docs: list, mode: str, seed: int,
                    common_words: frozenset, max_chars: int = 110_000) -> list[Segment]:
    """Redact a whole document, already split into paragraphs with spaCy Docs.

    Long documents are cut into namespace segments of at most ``max_chars``
    characters (about 26-30K tokens), each with independent placeholder IDs.  A
    segment that overflows the ID budget is split in half and retried; the number
    of such splits is recorded in ``stats['budget_splits']``.
    """
    out = []
    queue = segment_paragraphs(paras, max_chars)
    splits = 0
    while queue:
        g = queue.pop(0)
        try:
            seg = redact_segment([paras[i] for i in g], [nlp_docs[i] for i in g], doc_id,
                                 len(out), mode, seed, common_words)
        except IdBudgetExceeded:
            if len(g) == 1:
                splits += 1
                continue            # a single paragraph with >512 distinct names: dropped, logged
            h = len(g) // 2
            queue[:0] = [g[:h], g[h:]]
            splits += 1
            continue
        seg.stats['budget_splits'] = splits
        splits = 0
        out.append(seg)
    return out


def render_readable(text: str) -> str:
    """Human-readable form of redacted text (placeholders as ``<|PER|><|id_017|>``)."""
    def sub(m):
        c = ord(m.group(0))
        if c == ord(MARKER_CHAR):
            return MARKER_PIECE
        if TYPE_BASE <= c < TYPE_BASE + len(TYPES):
            return TYPE_PIECES[c - TYPE_BASE]
        if ID_BASE <= c < ID_BASE + ID_BUDGET:
            return ID_PIECES[c - ID_BASE]
        return '\ufffd'
    return PUA_RE.sub(sub, text)


def load_nlp():
    """spaCy pipeline used for detection: NER only, sentence-level context."""
    import spacy
    nlp = spacy.load('en_core_web_sm', exclude=['parser', 'lemmatizer', 'attribute_ruler', 'tagger', 'senter'])
    nlp.max_length = 2_000_000
    return nlp


def choose_mode(doc_id: str, seed: int, natural_fraction: float) -> str:
    h = int.from_bytes(hashlib.sha256(f'mode\0{seed}\0{doc_id}'.encode()).digest()[:8], 'big')
    return 'natural' if h / 2**64 < natural_fraction else 'placeholder'
