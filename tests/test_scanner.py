"""Fictional discovery fixtures; no benchmark labels or model dependencies."""
from dataclasses import FrozenInstanceError
import pytest
from redact.scanner import Candidate, scan


def discovered(text):
    return [(text[c.start:c.end], c.category) for c in scan(text)]


@pytest.mark.parametrize('text,expected', [
    ('Write to maya+repairs@example.com.', [('maya+repairs@example.com', 'EMAIL')]),
    ('Call +1 (202) 555-0147 ext. 23.', [('+1 (202) 555-0147 ext. 23', 'PHONE')]),
    ('Mobile: 202.555.0147 x23.', [('202.555.0147 x23', 'PHONE')]),
    ('I live at 18 Willow Street, unit 4B, Ottawa, ON K1A 0B1.',
     [('18 Willow Street, unit 4B, Ottawa, ON K1A 0B1', 'HOME_ADDRESS')]),
    ('My address is 18 Willow St., Apt 4B, Ottawa, ON K1A 0B1.',
     [('18 Willow St., Apt 4B, Ottawa, ON K1A 0B1', 'HOME_ADDRESS')]),
    ('I live at 42 Lantern Road, Ottawa. The gate opens tomorrow.',
     [('42 Lantern Road, Ottawa', 'HOME_ADDRESS')]),
    ('I live on Willow Street, in apartment 4B; the plumber arrives tomorrow.',
     [('Willow Street', 'HOME_ADDRESS'), ('apartment 4B', 'HOME_ADDRESS')]),
    ('Born May 12, 1998. Due June 3.', [('May 12, 1998', 'DOB'), ('June 3', 'DOB')]),
    ('Born 12 May 1998. Date: 05/12/1998.', [('12 May 1998', 'DOB'), ('05/12/1998', 'DOB')]),
    ('Born 1998-05-12.', [('1998-05-12', 'DOB')]),
    ('My tenant Maya Chen emailed me.', [('Maya Chen', 'PERSON')]),
    ('My name is Maya.', [('Maya', 'PERSON')]),
    ('Ask Élodie Martin and Zoe\u0308 Vale.', [('Élodie Martin', 'PERSON'), ('Zoe\u0308 Vale', 'PERSON')]),
    ('Rewrite this note: Maya Chen.', [('Maya Chen', 'PERSON')]),
])
def test_complete_candidate_spans(text, expected):
    assert discovered(text) == expected


def test_unicode_offsets_are_original_code_points_and_repeats_distinct():
    text = '😀 Maya Chen. Maya Chen.'
    result = scan(text)
    assert [(c.start, c.end) for c in result] == [(2, 11), (13, 22)]
    assert len({c.candidate_id for c in result}) == 2
    assert result == scan(text)
    assert all(c.rule_id.startswith('scanner-v1/') for c in result)


def test_candidates_are_immutable_and_do_not_store_original_text():
    candidate = scan('Contact maya@example.com.')[0]
    with pytest.raises(FrozenInstanceError):
        candidate.start = 0
    assert not hasattr(candidate, 'text')


@pytest.mark.parametrize('text', [
    '', 'Summarize three boxes arriving tomorrow.',
    'maya [at] example [dot] com', 'My birthday is next Tuesday.',
])
def test_clean_and_unsupported_formats_are_not_invented(text):
    assert scan(text) == ()


def test_adjacent_identifiers_and_nested_date_formats_remain_distinct():
    assert discovered('maya@example.com +1 202-555-0147; 1998-05-12') == [
        ('maya@example.com', 'EMAIL'), ('+1 202-555-0147', 'PHONE'), ('1998-05-12', 'DOB')]


@pytest.mark.parametrize('text', [None, b'hello', '\ud800', 'x' * 1201])
def test_invalid_source_is_rejected_without_echoing_content(text):
    with pytest.raises(ValueError) as error:
        scan(text)
    assert 'x' * 30 not in str(error.value)
    assert '\ud800' not in str(error.value)


def test_input_limit_is_inclusive():
    assert scan('x' * 1200) == ()


def test_name_titles_are_not_identifier_text():
    assert discovered('Professor Maya Chen will attend.') == [('Maya Chen', 'PERSON')]


def test_following_task_clauses_are_not_identifier_text():
    assert discovered('I live at 18 Willow Street, send the report tomorrow.') == [
        ('18 Willow Street', 'HOME_ADDRESS')]


def test_numeric_birthday_without_year_and_postal_boundary():
    assert discovered('My birthday is 05/12.') == [('05/12', 'DOB')]


def test_region_prefix_does_not_consume_a_following_word():
    assert discovered('I live at 18 Willow Street, Ottawa, send the report.') == [
        ('18 Willow Street, Ottawa', 'HOME_ADDRESS')]


@pytest.mark.parametrize('suffix', ['my plumber arrives tomorrow.', 'ZZ and then send the report.'])
def test_region_codes_do_not_consume_task_words_or_unknown_codes(suffix):
    assert discovered('I live at 18 Willow Street, Ottawa, '+suffix) == [
        ('18 Willow Street, Ottawa', 'HOME_ADDRESS')]


def test_supported_uppercase_regions_and_postcodes_stay_in_complete_address():
    assert discovered('My home is 18 Willow Street, Ottawa, ON K1A 0B1.') == [
        ('18 Willow Street, Ottawa, ON K1A 0B1', 'HOME_ADDRESS')]
    assert discovered('My home is 42 Lantern Road, Boston, MA 02108.') == [
        ('42 Lantern Road, Boston, MA 02108', 'HOME_ADDRESS')]
