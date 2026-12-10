"""Exact-source context is informational and independent of models/scanners."""
import pytest
from redact.context import sentence_context
from redact.contracts import ContractError


def test_repeated_value_uses_the_selected_occurrences_sentence():
    text='My birthday is May 12. The deadline is May 12.'
    first=text.index('May 12');second=text.rindex('May 12')
    assert sentence_context(text,first,first+6)==['My birthday is May 12.']
    assert sentence_context(text,second,second+6)==['The deadline is May 12.']
    assert text=='My birthday is May 12. The deadline is May 12.'


@pytest.mark.parametrize('text,quote,expected',[
    ('Email first.last@example.org. Then call.', 'first.last@example.org', ['Email first.last@example.org.']),
    ('The amount is 12.50 dollars. Keep it.', '12.50', ['The amount is 12.50 dollars.']),
    ('Dr. Mira Vale called. I replied.', 'Mira Vale', ['Dr. Mira Vale called.']),
    ('A. Vale called. I replied.', 'Vale', ['A. Vale called.']),
    ('Call +1 202.555.0106 ext. 23 about repairs. Then leave.', '+1 202.555.0106', ['Call +1 202.555.0106 ext. 23 about repairs.']),
    ('Meet at 18 Willow St. in Ottawa. Then leave.', '18 Willow St.', ['Meet at 18 Willow St. in Ottawa.']),
    ('She said, "May 12." Then left.', 'May 12', ['She said, "May 12."']),
    ('She asked, “May 12?” Then left.', 'May 12', ['She asked, “May 12?”']),
    ('🙂 My name is Zoe\u0308 Vale.\r\nDeadline June 3.', 'Zoe\u0308 Vale', ['🙂 My name is Zoe\u0308 Vale.']),
    ('First line\r\nSecond line without punctuation', 'Second', ['Second line without punctuation']),
    ('  No punctuation here  ', 'punctuation', ['No punctuation here']),
    ('Keep this; call Mira Vale. Next.', 'Mira Vale', ['Keep this; call Mira Vale.']),
])
def test_sentence_boundaries_preserve_literal_source_text(text,quote,expected):
    start=text.index(quote)
    actual=sentence_context(text,start,start+len(quote))
    assert actual==expected
    assert all(sentence in text for sentence in actual)


def test_quote_crossing_sentence_boundaries_has_each_sentence_in_source_order():
    text='First part. Second part? Third part!'
    start=text.index('part.');end=text.index('?')
    assert sentence_context(text,start,end)==['First part.','Second part?']


def test_context_handles_overlapping_occurrence_coordinates_and_separator_whitespace():
    assert sentence_context('aaaa',1,3)==['aaaa']
    text='First. \t Second.'
    assert sentence_context(text,6,9)==[]


@pytest.mark.parametrize('text,start,end',[
    (None,0,1),(123,0,1),('\ud800',0,1),('',0,1),
    ('fictional-secret',False,1),('fictional-secret',0,True),
    ('fictional-secret',-1,2),('fictional-secret',2,2),
    ('fictional-secret',0,99),('fictional-secret',1.0,2),
])
def test_invalid_source_or_bounds_raise_sanitized_errors(text,start,end):
    with pytest.raises(ContractError) as exc:
        sentence_context(text,start,end)
    assert 'fictional-secret' not in str(exc.value)
