import pytest
from scripts.import_accident9k import validate


def test_accident_labels():
    assert validate(b"") == 0
    assert validate(b"0 0.5 0.5 1 1\n0 .1 .1 .1 .1") == 2


@pytest.mark.parametrize(
    "raw", [b"1 .5 .5 .1 .1", b"0 .01 .1 .9 .1", b"0 nan .1 .1 .1", b"0 .1 .1 0 .1"]
)
def test_invalid_accident_labels(raw):
    with pytest.raises(ValueError):
        validate(raw)
