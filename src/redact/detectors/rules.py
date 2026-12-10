"""Versioned, deterministic policy actions over the shared candidate scanner."""
from hashlib import sha256
import re
from time import perf_counter

from ..contracts import (ACTIONS, CATEGORIES, ContractError, Detection, DetectorConfig,
                         Finding, _label, _require, _utf8, validate)
from ..policy import Policy
from ..scanner import LEXICON_REVISION, MAX_INPUT_CHARS, scan

RULES_REVISION = 'rules-v1'
SUPPORTED_POLICY_REVISION = 'eb04171b42caef2f93ad84af061dbec459962ef80998683fdc93bbd7b4da0d80'
_POLICY_TEXT_HASH = 'a1b2bdd3a07fa905dab312fe5bae27ac8d05213ba008a2b3b51d86506e2a6ef0'
_CONTEXT_BEFORE = 96
_CONTEXT_AFTER = 64

_PRIVATE_PERSON = re.compile(
    r'\b(?:tenant|landlord|child|daughter|son|mother|father|sister|brother|wife|husband|'
    r'partner|friend|customer|client|coworker|colleague|correspondent|patient)\b|'
    r'\b(?:my name is|I am|I\x27m|emailed me|wrote to me|private (?:email|message|letter))\b', re.I)
_PUBLIC_PERSON = re.compile(
    r'\bpublic reference\b|\b(?:published|novel|book|poem|credited|credits)\b', re.I)
_AUTHOR = re.compile(r'\b(?:author|writer|poet|credits|credited)\b', re.I)
_PERSONAL_EMAIL = re.compile(
    r'\b(?:my|your|his|her|their|our|personal|private)(?:[ \t]+(?:personal|private|contact)){0,2}'
    r'[ \t]+(?:e-?mail|address)\b|\b(?:email me|reach me|contact me)\b|'
    r'\b(?:tenant|customer|client|coworker)\x27s[ \t]+email\b', re.I)
_PERSONAL_PHONE = re.compile(
    r'\b(?:my|your|his|her|their|our|personal|private)(?:[ \t]+(?:personal|private|contact)){0,2}'
    r'[ \t]+(?:mobile|cell(?:phone)?|phone|telephone|number|line)\b|\b(?:call me|reach me)\b', re.I)
_PUBLIC = re.compile(r'\b(?:public|published|publicly listed|official public)\b', re.I)
_ORGANIZATION = re.compile(r'\b(?:support|helpdesk|help desk|organization(?:al)?|office|company|switchboard|reception|library|business)\b', re.I)
_RESIDENCE = re.compile(
    r'\b(?:I|we|he|she|they)[ \t]+(?:live|lives|reside|resides)\b|'
    r'\b(?:my|your|his|her|their|our|tenant\x27s)[ \t]+(?:home|residence|address|apartment)\b|'
    r'\b(?:home address|residential address|private residence)\b', re.I)
_PUBLIC_PLACE = re.compile(r'\b(?:library|venue|museum|public office|town hall|community cent(?:er|re))\b', re.I)
_BIRTH = re.compile(r'\b(?:born|birthday|birth date|date of birth|DOB)\b', re.I)
_SAFE_DATE = re.compile(r'\b(?:deadline|due|appointment|delivery|arriv(?:e|es|al)|event|meeting|schedule|service date)\b', re.I)
_NOT_PHONE = re.compile(r'\b(?:order|reference|invoice|tracking)[ \t]+(?:number|id|code)\b', re.I)
_CLAUSE = re.compile(
    r'\b(?:but|whereas|while)\b|'
    r'\band\b(?=[ \t]+(?:my|your|his|her|their|our|the|public|personal|private|I|email|contact|call|write|send)\b)|'
    r',(?=[ \t]+(?:email|contact|call|write|send)\b)', re.I)


def _context(text, candidate, candidates):
    """Sentence-local, bounded cues; ignore punctuation inside any candidate.

    Use clause boundaries to keep explicit contrasting roles occurrence-specific.
    The baseline deliberately sends remaining ambiguity to REVIEW.
    """
    breaks = []
    for m in re.finditer(r'[.!?;\n](?=\s|$)', text):
        if not any(c.start <= m.start() < c.end for c in candidates):
            breaks.append((m.start(), m.end()))
    breaks.extend((m.start(), m.end()) for m in _CLAUSE.finditer(text)
                  if not any(c.start <= m.start() < c.end for c in candidates))
    left = max((end for start, end in breaks if end <= candidate.start), default=0)
    right = min((start for start, end in breaks if start >= candidate.end), default=len(text))
    left = max(left, candidate.start - _CONTEXT_BEFORE)
    right = min(right, candidate.end + _CONTEXT_AFTER)
    # No identifier value may supply cues for itself or another occurrence.
    # Preserve original window coordinates while masking every intersecting span.
    context = list(text[left:right])
    for other in candidates:
        for offset in range(max(left, other.start), min(right, other.end)):
            context[offset-left] = ' '
    return ''.join(context)


def _decide(text, candidate, candidates):
    context = _context(text, candidate, candidates)
    category = candidate.category
    if category == 'PERSON':
        private = bool(_PRIVATE_PERSON.search(context))
        public = bool(_PUBLIC_PERSON.search(context) and _AUTHOR.search(context))
        # Public reputation does not override a private relationship/use.
        if private:
            return 'REDACT', 'private-person-v1'
    elif category == 'EMAIL':
        private = bool(_PERSONAL_EMAIL.search(context))
        public = bool(_PUBLIC.search(context) and _ORGANIZATION.search(context))
    elif category == 'PHONE':
        private = bool(_PERSONAL_PHONE.search(context))
        public = bool((_PUBLIC.search(context) and _ORGANIZATION.search(context))
                      or _NOT_PHONE.search(context))
    elif category == 'HOME_ADDRESS':
        private = bool(_RESIDENCE.search(context))
        public = bool(_PUBLIC.search(context) and _PUBLIC_PLACE.search(context))
    else:
        private = bool(_BIRTH.search(context))
        public = bool(_SAFE_DATE.search(context))
    if private and public:
        return 'REVIEW', 'conflicting-cues-v1'
    if private:
        return 'REDACT', 'private-'+category.lower()+'-v1'
    if public:
        return 'KEEP', 'safe-'+category.lower()+'-v1'
    return 'REVIEW', 'weak-cues-v1'


def detect(text, policy, config, *, input_revision):
    """Return a complete rules attempt, with no partial findings on ERROR.

    Caller/schema errors that cannot form an A02 record (non-UTF-8 text, invalid
    config type or blank input revision) raise sanitized ContractError. Valid
    records with unsupported policy/config pins or length limits return ERROR.
    This adapter implements only the approved v1.0 policy, not arbitrary prose.
    """
    started = perf_counter()
    raw = _utf8(text, 'text')
    _require(type(config) is DetectorConfig, 'config')
    _require(type(policy) is Policy, 'policy')
    _label(input_revision, 'input_revision')
    source_hash = sha256(raw).hexdigest()

    def error(code):
        return Detection('rules', config, input_revision, source_hash, 'ERROR',
                         error_code=code, timing_ms=(perf_counter()-started)*1000)

    try:
        policy.validate_config(config)
    except ContractError:
        return error('CONFIGURATION_MISMATCH')
    if config.revision != RULES_REVISION:
        return error('UNSUPPORTED_CONFIGURATION')
    try:
        supported = (policy.policy_id == 'privacy-policy-v1.0' and policy.version == '1.0'
                     and policy.revision == SUPPORTED_POLICY_REVISION
                     and policy.categories == CATEGORIES and policy.actions == ACTIONS
                     and sha256(_utf8(policy.instruction_text, 'policy instructions')).hexdigest()
                     == _POLICY_TEXT_HASH)
    except ContractError:
        supported = False
    if not supported:
        return error('UNSUPPORTED_POLICY')
    if len(text) > MAX_INPUT_CHARS:
        return error('INPUT_TOO_LONG')
    try:
        candidates = scan(text)
        findings = []
        for candidate in candidates:
            action, rule = _decide(text, candidate, candidates)
            findings.append(Finding(candidate.candidate_id, candidate.start, candidate.end,
                                    candidate.category, action,
                                    f'{candidate.rule_id};{RULES_REVISION}/{LEXICON_REVISION}/{rule}'))
        detection = Detection('rules', config, input_revision, source_hash,
                              'COMPLETE', tuple(findings), timing_ms=(perf_counter()-started)*1000)
        validate(text, detection, input_revision=input_revision, config=config)
    except ContractError:
        return error('INVALID_FINDINGS')
    return detection
