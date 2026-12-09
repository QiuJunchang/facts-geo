from __future__ import annotations

import pytest
from pydantic import ValidationError

from geo.models import QueryPlan, Split


def test_query_plan_rejects_leakage() -> None:
    with pytest.raises(ValidationError, match="leakage"):
        QueryPlan(opt=["Q01"], val=["Q01"], test=["Q02"])


def test_query_plan_keeps_test_sealed() -> None:
    plan = QueryPlan(opt=["Q01"], val=["Q02"], test=["Q03"])
    assert plan.ids(Split.VAL) == ["Q02"]
    with pytest.raises(PermissionError, match="sealed"):
        plan.ids(Split.TEST)
    assert plan.ids(Split.TEST, unseal_test=True) == ["Q03"]
