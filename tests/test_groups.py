"""Checks the two grouping rules."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments"))
from group_speed import large, small


@pytest.mark.parametrize("users", range(1, 16))
def test_every_user_has_a_place_and_no_group_leaves_its_size(users):
    assert all(2 <= n <= 5 for n in small(users)) and all(6 <= n <= 15 for n in large(users))
    assert sum(small(users)) == max(users, 2) and sum(large(users)) == max(users, 6)


def test_a_sixth_user_splits_the_group():
    assert small(5) == [5] and small(6) == [3, 3] and small(11) == [4, 4, 3]
