"""Model-free sentence context over exact original-text coordinates."""
import re

from .contracts import _require, _utf8


_BREAK = re.compile(r'''(?P<punct>[.!?]+)["'”’\)\]]*|\r\n|[\r\n\u2028\u2029]''')
_ABBREVIATIONS = frozenset(('dr.', 'mr.', 'mrs.', 'ms.', 'prof.', 'sr.', 'jr.',
    'st.', 'rd.', 'ave.', 'blvd.', 'ln.', 'ct.', 'apt.', 'ext.', 'vs.', 'e.g.', 'i.e.',
    'jan.', 'feb.', 'mar.', 'apr.', 'jun.', 'jul.', 'aug.', 'sep.', 'sept.',
    'oct.', 'nov.', 'dec.'))


def sentence_context(text: str, start: int, end: int) -> list[str]:
    """Return exact sentence slices intersecting [start, end), in source order.

    English display heuristic: terminal punctuation/closers or line breaks,
    protecting common abbreviations/initials. Only outer whitespace is trimmed.
    It makes no policy decision and cannot alter the supplied evidence span.
    """
    _utf8(text, 'context source')
    _require(type(start) is int and type(end) is int and 0 <= start < end <= len(text),
             'context span')
    spans=[]
    left=0
    for match in _BREAK.finditer(text):
        if match.group('punct') and match.end()<len(text) and not text[match.end()].isspace():
            continue
        if match.group('punct')=='.':
            token_start=match.start()
            while token_start>0 and (text[token_start-1].isalpha() or text[token_start-1]=='.'):
                token_start-=1
            token=text[token_start:match.start()+1]
            if (token.casefold() in _ABBREVIATIONS
                    or len(token)==2 and token[0].isupper()
                    or re.fullmatch(r'(?:[A-Za-z]\.){2,}',token)):
                continue
        spans.append((left,match.end()))
        left=match.end()
    spans.append((left,len(text)))
    result=[]
    for left,right in spans:
        while left<right and text[left].isspace():left+=1
        while right>left and text[right-1].isspace():right-=1
        if left<right and left<end and start<right:
            result.append(text[left:right])
    return result
