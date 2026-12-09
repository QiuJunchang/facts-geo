from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, model_validator


class Stage(StrEnum):
    EXPLORE = "explore"
    SELECT = "select"
    DECIDE = "decide"


class Split(StrEnum):
    OPT = "opt"
    VAL = "val"
    TEST = "test"


class Fact(BaseModel):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    kind: str = "capability"
    conditions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    forbidden_forms: list[str] = Field(default_factory=list)
    source_span: str | None = None


class Product(BaseModel):
    product_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    category: str = ""
    fact_version: str = Field(min_length=1)
    facts_text: str = ""
    original_copy: str = ""
    public_needs: list[str] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    required_fact_ids: list[str] = Field(default_factory=list)
    forbidden_names: list[str] = Field(default_factory=list)
    max_chars: int = Field(default=1200, ge=100)
    status: str = "active"
    document_mode: bool = False
    source_path: str | None = None

    @model_validator(mode="after")
    def validate_required_facts(self) -> Product:
        ids = [fact.id for fact in self.facts]
        if len(ids) != len(set(ids)):
            raise ValueError("fact ids must be unique")
        missing = set(self.required_fact_ids) - set(ids)
        if self.facts and missing:
            raise ValueError(f"required facts not found: {sorted(missing)}")
        return self


class Intent(BaseModel):
    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    stage: Stage = Stage.SELECT
    fact_ids: list[str] = Field(default_factory=list)
    split: Split = Split.OPT
    group_id: str = ""
    intent_type: str = "application"
    level: Literal["direct", "task", "implicit"] = "task"


class FactList(BaseModel):
    product_id: str
    facts: list[Fact] = Field(default_factory=list)


class IntentList(BaseModel):
    intents: list[Intent] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_intent_ids(self) -> IntentList:
        intent_ids = [item.id for item in self.intents]
        if len(intent_ids) != len(set(intent_ids)):
            raise ValueError("intent ids must be unique")
        return self


class QueryPlan(BaseModel):
    opt: list[str] = Field(default_factory=list)
    val: list[str] = Field(default_factory=list)
    test: list[str] = Field(default_factory=list)
    test_sealed: bool = True

    @model_validator(mode="after")
    def validate_disjoint(self) -> QueryPlan:
        values = [*self.opt, *self.val, *self.test]
        if len(values) != len(set(values)):
            raise ValueError("intent leakage detected across opt/val/test")
        if not self.opt or not self.val or not self.test:
            raise ValueError("opt, val and test must each contain at least one intent")
        return self

    def ids(self, split: Split, *, unseal_test: bool = False) -> list[str]:
        if split == Split.TEST and self.test_sealed and not unseal_test:
            raise PermissionError("test query set is sealed")
        return list(getattr(self, split.value))


class Candidate(BaseModel):
    id: str
    text: str
    fact_ids: list[str] = Field(default_factory=list)
    strategy: str = ""
    parent_id: str | None = None
    round_idx: int = 0
    rule_ids: list[str] = Field(default_factory=list)
    selected_rule_ids: list[str] = Field(default_factory=list)
    edit_ratio: float = Field(default=0, ge=0, le=1)


class CandidateList(BaseModel):
    candidates: list[Candidate]


class CheckIssue(BaseModel):
    type: str
    message: str


class CheckResult(BaseModel):
    candidate_id: str
    passed: bool
    issues: list[CheckIssue] = Field(default_factory=list)
    warnings: list[CheckIssue] = Field(default_factory=list)


class Observation(BaseModel):
    candidate_id: str
    product_id: str
    intent_id: str
    query: str
    run: int = Field(default=1, ge=1)
    source: str = "mock"
    listed: bool
    rank: int | None = Field(default=None, ge=1)
    reason: str = ""
    reason_length: int = Field(default=0, ge=0)
    fact_hits: list[str] = Field(default_factory=list)
    is_mock: bool = False
    rank_status: Literal["ok", "missing"] = "ok"
    reason_score: float | None = Field(default=None, ge=0, le=1)
    reason_metrics: dict[str, float] = Field(default_factory=dict)
    reason_score_source: str = "missing"
    joint_score: float | None = Field(default=None, ge=0, le=1)
    context_hash: str = ""
    generator: str = ""
    evaluation_version: str = "rank-reason-v1"
    raw_response: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_rank(self) -> Observation:
        if self.listed and self.rank is None and self.rank_status != "missing":
            raise ValueError("listed observation requires rank")
        if not self.listed:
            self.rank = None
        self.reason_length = len(self.reason)
        self.is_mock = self.is_mock or self.source == "mock"
        return self


class PreferenceRule(BaseModel):
    rule_id: str
    instruction: str
    applicable_intents: list[str] = Field(default_factory=lambda: ["general"])
    source_reference: str = "manual_demo"
    version: str = "demo-v1"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Recommendation(BaseModel):
    product_id: str
    reason: str = Field(min_length=1, validation_alias=AliasChoices("reason", "text"))


class RecommendationList(BaseModel):
    recommendations: list[Recommendation]


class Decision(BaseModel):
    product_id: str
    candidate_id: str
    evaluation_complete: bool
    reason: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LLMConfig(BaseModel):
    provider: str = "fake"
    model: str = ""
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "GEO_LLM_API_KEY"
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    timeout_seconds: float = Field(default=60.0, gt=0)
    seed: int | None = 42
    semantic_verification: bool = False
    enable_thinking: bool | None = None
    wire_api: Literal["chat_completions", "responses"] = "chat_completions"
    reasoning_effort: str | None = None
    max_total_calls: int = Field(default=100, ge=1)
    max_total_tokens: int = Field(default=500000, ge=1)
    max_output_tokens: int = Field(default=4096, ge=1)


class PipelineConfig(BaseModel):
    max_candidates: int = Field(default=5, ge=1, le=10)
    allow_external_links: bool = False
    min_observations: int = Field(default=2, ge=1, le=10)
    split_seed: int = 42
    max_rounds: int = Field(default=1, ge=1, le=10)
    patience: int = Field(default=1, ge=1)
    rule_path: str | None = None
    max_edit_ratio: float = Field(default=1, ge=0, le=1)
    method: Literal["query_aware", "original", "generic", "fixed_rules"] = "query_aware"
    query_style: Literal["scenario_recommendation", "general"] = "scenario_recommendation"


class PlatformConfig(BaseModel):
    adapter: str = "mock"
    manual_observations_path: str | None = None
    context_path: str | None = None


class ScoringConfig(BaseModel):
    rank_weight: float = Field(default=0.5, gt=0, lt=1)
    reason_weight: float = Field(default=0.5, gt=0, lt=1)
    combination: Literal["weighted_sum", "product"] = "weighted_sum"
    reason_mode: Literal["grounded", "provided", "length"] = "grounded"
    reason_length_scale: int = Field(default=200, ge=1)
    min_delta: float = Field(default=0.01, ge=0)
    max_group_drop: float = Field(default=0.1, ge=0, le=1)
    definition: str = "local_proxy_not_official"

    @model_validator(mode="after")
    def validate_weights(self) -> ScoringConfig:
        if abs(self.rank_weight + self.reason_weight - 1) > 1e-8:
            raise ValueError("rank_weight + reason_weight must equal 1")
        return self


class PathsConfig(BaseModel):
    run_root: str = "./runs"
    prompt_root: str = "./prompts"
    outputs_root: str = "./outputs"


class AppConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    platform: PlatformConfig = Field(default_factory=PlatformConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)


class RunManifest(BaseModel):
    run_id: str
    product_id: str
    fact_version: str
    config: AppConfig
    code_version: str
    stage: str = "initialized"
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class PortfolioEntry(BaseModel):
    product_id: str
    fact_version: str
    run_dir: str
    candidate_id: str
    text: str


class Portfolio(BaseModel):
    expected_products: list[str] = Field(default_factory=list)
    entries: list[PortfolioEntry] = Field(default_factory=list)
