from text import truncate


def test_cut_text_is_exactly_the_limit_long():
    assert len(truncate("abcdefghij", 5)) == 5
