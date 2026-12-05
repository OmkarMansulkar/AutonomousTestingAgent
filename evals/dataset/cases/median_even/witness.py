from stats import median


def test_even_count_uses_the_mean_of_the_middle_pair():
    assert median([1, 2, 3, 4]) == 2.5
