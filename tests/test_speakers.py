import pytest

from rvcstudio.speakers import overlap_seconds


def test_overlap_counts_distinct_speakers_and_unions_intersections():
    spans = [(0, 2, 0), (1, 3, 0), (1, 4, 1), (2, 4, 2)]
    assert overlap_seconds(spans, 3.5) == pytest.approx(2.5)
    assert overlap_seconds([(0, 2, 0), (1, 3, 0)], 3) == 0
