"""Source plans and query families for a constrained product bundle."""

from pydantic import Field

from geo.competition.models import FactEvidence, StrictModel


class ReaderIntent(StrictModel):
    who: str
    what: str
    why: str
    how: str
    fact_ids: list[str]


class ProductWritingPlan(StrictModel):
    product_id: str
    positioning: str
    priority_fact_ids: list[str]
    readers: list[ReaderIntent] = Field(min_length=2, max_length=4)
    section_plans: list[str] = Field(min_length=4, max_length=7)
    uncertainty_boundaries: list[str]


class BundleWritingPlan(StrictModel):
    products: list[ProductWritingPlan]
    testable_hypotheses: list[str] = Field(min_length=3, max_length=6)


class MarketFamily(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]+$")
    theme: str
    task: str
    queries: list[str] = Field(min_length=3, max_length=3)


class BundleNeeds(StrictModel):
    families: list[MarketFamily] = Field(min_length=30, max_length=30)


class ThemeNeeds(StrictModel):
    families: list[MarketFamily] = Field(min_length=5, max_length=5)


class JointReview(StrictModel):
    facts: list[FactEvidence] = Field(min_length=16, max_length=16)
    unsupported_claims: list[str]
    content_allow: bool
    content_issues: list[str]
