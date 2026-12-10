"""Bounded, model-free proposals; a match is not a privacy decision.

Coordinates always index the exact original Python string. Pattern and lexicon
changes require a new SCANNER_REVISION and detector configuration revision.
"""
from dataclasses import dataclass
import re

from .contracts import CATEGORIES, _label, _require, _utf8

SCANNER_REVISION = 'scanner-v1'
LEXICON_REVISION = 'english-cues-v1'
MAX_INPUT_CHARS = 1200


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    start: int
    end: int
    category: str
    rule_id: str

    def __post_init__(self):
        _label(self.candidate_id, 'candidate_id')
        _label(self.rule_id, 'rule_id')
        _require(type(self.start) is int and type(self.end) is int
                 and 0 <= self.start < self.end, 'candidate span')
        _require(type(self.category) is str and self.category in CATEGORIES,
                 'candidate category')


# Every repetition is bounded. Input length is bounded before any matching.
_EMAIL = re.compile(
    r'(?<![\w.+%\-])'
    r'[A-Za-z0-9][A-Za-z0-9.!#$%&\x27*+/=?^_`{|}~\-]{0,63}'
    r'@(?:[A-Za-z0-9][A-Za-z0-9\-]{0,62}\.){1,5}[A-Za-z]{2,24}'
    r'(?![\w@\-])')
_PHONE = re.compile(
    r'(?<![\w+])(?:\+[1-9][0-9]{0,2}[ \t.\-]?)?'
    r'(?:\([0-9]{3}\)|[0-9]{3})[ \t.\-]?[0-9]{3}[ \t.\-]?[0-9]{4}'
    r'(?:[ \t]*(?:ext(?:ension)?\.?|x|#)[ \t]*[0-9]{1,6})?(?!\w)', re.I)
_MONTH = (r'(?:January|February|March|April|May|June|July|August|September|'
          r'October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)')
_DAY = r'(?:3[01]|[12][0-9]|0?[1-9])(?:st|nd|rd|th)?'
_DATE_PATTERNS = (
    ('date-short-v1', re.compile(r'(?<!\w)(?:0?[1-9]|[12][0-9]|3[01])[/\-](?:0?[1-9]|[12][0-9]|3[01])(?!\w)')),
    ('date-iso-v1', re.compile(r'(?<!\w)[0-9]{4}-[01][0-9]-[0-3][0-9](?!\w)')),
    ('date-numeric-v1', re.compile(r'(?<!\w)[0-9]{1,2}[/\-][0-9]{1,2}[/\-](?:[0-9]{4}|[0-9]{2})(?!\w)')),
    ('date-month-v1', re.compile(r'\b'+_MONTH+r'[ \t]+'+_DAY+r'(?:,?[ \t]+[0-9]{4})?(?!\w)', re.I)),
    ('date-day-v1', re.compile(r'\b'+_DAY+r'[ \t]+'+_MONTH+r'(?:,?[ \t]+[0-9]{4})?(?!\w)', re.I)),
)
_WORD = r'[^\W\d_](?:[^\W\d_]|[\u0300-\u036f\x27’\-]){0,39}'
_SUFFIX = r'(?:Street|Road|Avenue|Lane|Drive|Boulevard|Court|Way|Crescent|Place|St\.?|Rd\.?|Ave\.?|Ln\.?|Dr\.?|Blvd\.?|Ct\.?)'
_STREET = r'(?:'+_WORD+r'[ \t]+){1,5}'+_SUFFIX+r'(?!\w)'
_UNIT = r'(?:unit|apt\.?|apartment|suite|#)[ \t]*[A-Za-z0-9][A-Za-z0-9\-]{0,9}'
_CAP_WORD = r'[A-ZÀ-ÖØ-Þ][\w\u0300-\u036f\x27’\-]{0,39}'
_LOCALITY = r'(?-i:(?:'+_CAP_WORD+r'[ \t]+){0,2}'+_CAP_WORD+r')'
_REGION = (r'(?:AB|BC|MB|NB|NL|NS|NT|NU|ON|PE|QC|SK|YT|'
           r'AL|AK|AZ|AR|CA|CO|CT|DE|DC|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|'
           r'MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|'
           r'SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY)')
_REGION_POSTAL = (r'(?-i:'+_REGION+
    r'(?:[ \t]+(?:[A-Z][0-9][A-Z][ \t]?[0-9][A-Z][0-9]|[0-9]{5}(?:-[0-9]{4})?))?)(?!\w)')

_ADDRESS = re.compile(
    r'(?<!\w)[0-9]{1,6}[A-Za-z]?[ \t]+'+_STREET+
    r'(?:[ \t]*,?[ \t]+'+_UNIT+r')?'
    r'(?:,[ \t]*'+_LOCALITY+r'(?:,[ \t]*'+_REGION_POSTAL+r')?)?', re.I)
_PARTIAL_STREET = re.compile(
    r'\b(?:[A-ZÀ-ÖØ-Þ][\w’\x27\-]{0,39}[ \t]+){1,5}(?i:'+_SUFFIX+r')(?!\w)')
_PARTIAL_UNIT = re.compile(r'\b'+_UNIT+r'(?!\w)', re.I)
_NAME_WORD = re.compile(_WORD)
_INTRO = re.compile(r'\b(?:my name is|name:|named|called|I am|I\x27m)[ \t]+('+_WORD+r')\b', re.I)
# Common title-case words are bounded lexicon exclusions, not an NER model.
_NON_NAMES = frozenset(('My', 'The', 'A', 'An', 'Ask', 'Contact', 'Call', 'Write',
    'Summarize', 'Rewrite', 'Born', 'Due', 'Date', 'Meet', 'Please', 'Ignore',
    'May', 'June', 'July', 'April', 'August', 'Monday', 'Tuesday', 'Wednesday',
    'Thursday', 'Friday', 'Saturday', 'Sunday', 'January', 'February', 'March',
    'September', 'October', 'November', 'December', 'Public', 'Published', 'Professor', 'Doctor', 'Dr', 'Mr', 'Mrs', 'Ms'))


def scan(text: str) -> tuple[Candidate, ...]:
    """Return ordered, distinct proposals without assigning actions or logging text.

    Raises a sanitized ContractError for invalid UTF-8 text or >1,200 code points.
    Unsupported formats may be missed; an empty tuple is not a safety verdict.
    """
    _utf8(text, 'text')
    _require(len(text) <= MAX_INPUT_CHARS, 'input length')
    proposals = []

    def add(start, end, category, rule):
        proposals.append((start, end, category, rule))

    for category, pattern, rule in (
        ('EMAIL', _EMAIL, 'email-v1'), ('PHONE', _PHONE, 'phone-nanp-v1'),
        ('HOME_ADDRESS', _ADDRESS, 'address-street-v1'),
    ):
        for m in pattern.finditer(text):
            add(m.start(), m.end(), category, rule)
    for rule, pattern in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            add(m.start(), m.end(), 'DOB', rule)
    # Partial streets/units are proposals even without a residential cue.
    for rule, pattern in (('address-component-v1', _PARTIAL_STREET),
                          ('address-unit-v1', _PARTIAL_UNIT)):
        for m in pattern.finditer(text):
            add(m.start(), m.end(), 'HOME_ADDRESS', rule)

    words = list(_NAME_WORD.finditer(text))
    i = 0
    while i < len(words):
        first = words[i]
        if not first.group()[0].isupper() or first.group() in _NON_NAMES:
            i += 1
            continue
        j = i + 1
        while j < len(words) and j-i < 4:
            word = words[j]
            if (not word.group()[0].isupper() or word.group() in _NON_NAMES
                    or not re.fullmatch(r'[ \t]+', text[words[j-1].end():word.start()])):
                break
            j += 1
        if j-i >= 2:
            add(first.start(), words[j-1].end(), 'PERSON', 'name-capitals-v1')
        i = j
    for m in _INTRO.finditer(text):
        if m.group(1)[0].isupper() and m.group(1) not in _NON_NAMES:
            add(m.start(1), m.end(1), 'PERSON', 'name-introduction-v1')

    # Prefer complete spans over contained variants in the same category.
    # Name-like street/locality tokens are already represented by the address.
    selected = []
    for item in sorted(set(proposals), key=lambda p: (p[0], -p[1], p[2], p[3])):
        start, end, category, rule = item
        if any(a <= start and end <= b and (cat == category or
               (category == 'PERSON' and cat in ('HOME_ADDRESS', 'EMAIL')))
               for a, b, cat, _ in proposals if (a, b, cat, _) != item
               and (a < start or end < b or cat != category)):
            continue
        if not any(a == start and b == end and cat == category for a,b,cat,_ in selected):
            selected.append(item)
    selected.sort(key=lambda p: (p[0], p[1], p[2]))
    return tuple(Candidate(f'c{i}', a, b, cat, f'{SCANNER_REVISION}/{rule}')
                 for i, (a,b,cat,rule) in enumerate(selected, 1))
