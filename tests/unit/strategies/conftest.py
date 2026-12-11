from __future__ import annotations

import pytest
from framekit import make_frame


@pytest.fixture
def frame() -> object:
    return make_frame
