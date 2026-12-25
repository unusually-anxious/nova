from calc import add_numbers, subtract_numbers


def test_add():
    assert add_numbers(5, 3) == 8


def test_subtract():
    assert subtract_numbers(5, 3) == 2
