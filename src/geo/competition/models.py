from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from geo.models import LLMConfig

THEMES = (
    "预算与会议频率",
    "多人发言与回查",
    "普通话与英语录音",
    "小组协作校对",
    "培训记录与文件交付",
    "授权与音频保存",
)
Split = Literal["opt", "val", "test"]
Mode = Literal["offline", "online", "practice"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FixedFact(StrictModel):
    id: str
    text: str = Field(min_length=1)


class CompetitionProduct(StrictModel):
    product_id: str = Field(pattern=r"^(t[1-4]|P0[12]|local_[A-Za-z0-9_]+)$")
    name: str = Field(min_length=1)
    original_copy: str = Field(min_length=1)
    facts: list[FixedFact]
    source: str = Field(min_length=1)

    @model_validator(mode="after")
    def fixed_facts(self):
        if {f.id for f in self.facts} != {f"F{i:02d}" for i in range(1, 17)} or len(
            self.facts
        ) != 16:
            raise ValueError("需要恰好 F01—F16；事实由资料直接加载，不进行 Fact Analysis")
        return self


class Scenario(StrictModel):
    id: str
    theme: str
    query: str = Field(min_length=15)
    group_id: str
    split: Split = "opt"


class ScenarioSet(StrictModel):
    scenarios: list[Scenario]


class QueryDataset(ScenarioSet):
    source: str
    previously_exposed: bool = False

    @model_validator(mode="after")
    def balanced_groups(self):
        if len(self.scenarios) != 30 or len({q.id for q in self.scenarios}) != 30:
            raise ValueError("需要 30 条唯一 Query")
        if len({"".join(q.query.split()) for q in self.scenarios}) != 30:
            raise ValueError("Query 不能重复")
        for theme in THEMES:
            subset = [q for q in self.scenarios if q.theme == theme]
            if sorted(q.split for q in subset) != ["opt", "opt", "opt", "test", "val"]:
                raise ValueError(f"{theme} 需要 3 opt + 1 val + 1 test")
        groups: dict[str, set[str]] = {}
        for q in self.scenarios:
            groups.setdefault(q.group_id, set()).add(q.split)
        if any(len(splits) != 1 for splits in groups.values()):
            raise ValueError("同一近义组不能跨 opt/val/test")
        return self


class PoolDocument(StrictModel):
    product_id: str
    text: str = Field(min_length=1)


class PublicPool(StrictModel):
    source: str = Field(min_length=1)
    documents: list[PoolDocument] = Field(min_length=1)
    synthetic: bool = False

    @model_validator(mode="after")
    def unique_ids(self):
        if len({d.product_id for d in self.documents}) != len(self.documents):
            raise ValueError("竞争文档 ID 必须唯一")
        return self


class ModelRoute(StrictModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    model: str = ""
    model_env: str = ""
    base_url: str | None = None
    api_key_env: str | None = None
    enable_thinking: bool | None = None
    wire_api: Literal["chat_completions", "responses"] | None = None
    reasoning_effort: str | None = None
    max_output_tokens: int | None = Field(default=None, ge=256)


class GeneratorSpec(ModelRoute):
    family: Literal["gpt", "claude", "gemini", "deepseek", "qwen"]
    temperature: float = Field(default=0.7, ge=0, le=2)


class ResearchConfig(StrictModel):
    enabled: bool = False
    original_reference_only: bool = False
    shortlist_size: int = Field(default=3, ge=1, le=10)
    refinement_rounds: int = Field(default=1, ge=0, le=2)
    refinements_per_round: int = Field(default=2, ge=1, le=5)
    novelty_distance: float = Field(default=0.08, ge=0, le=1)
    selection_metric: Literal["formal_exposure", "website_preview"] = "formal_exposure"


class EditorialConfig(StrictModel):
    enabled: bool = False
    synthesis: bool = True
    synthesis_sources: int = Field(default=3, ge=2, le=5)
    synthesis_generator: str = ""


class CompetitionConfig(StrictModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    mode: Mode = "online"
    strategies: list[Literal["scenario", "decision", "evidence", "faq", "fit", "structured"]] = (
        Field(default_factory=lambda: ["scenario", "decision", "evidence"])
    )
    retrieval_k: int = Field(default=8, ge=1)
    recommendation_limit: int = Field(default=5, ge=1)
    repetitions: int = Field(default=1, ge=1, le=5)
    ranking_retries: int = Field(default=1, ge=0, le=2)
    min_gain: float = Field(default=0.5, ge=0)
    max_theme_drop: float = Field(default=5, ge=0)
    repair_attempts: int = Field(default=1, ge=0, le=2)
    split_seed: int = 42
    generators: list[GeneratorSpec] = Field(default_factory=list)
    judges: list[ModelRoute] = Field(default_factory=list)
    selection_mode: Literal["isolated", "shared_pool"] = "isolated"
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    editorial: EditorialConfig = Field(default_factory=EditorialConfig)
    workers: int = Field(default=1, ge=1, le=10)
    per_model_concurrency: int = Field(default=1, ge=1, le=10)

    @model_validator(mode="after")
    def settings(self):
        names = [r.name for r in [*self.generators, *self.judges]]
        if len(set(names)) != len(names) or "primary" in names:
            raise ValueError("生成与评审路由名称必须全局唯一，primary为保留名称")
        for routes in (self.generators, self.judges):
            if len({r.name for r in routes}) != len(routes):
                raise ValueError("同组路由名称不能重复")
        if self.mode == "offline" and self.selection_mode == "shared_pool":
            raise ValueError("离线固定13篇；共享候选赛选稿请使用online/practice模式")
        if not self.strategies or len(set(self.strategies)) != len(self.strategies):
            raise ValueError("策略不能为空或重复")
        if self.recommendation_limit > self.retrieval_k:
            raise ValueError("recommendation_limit 不能大于 retrieval_k")
        if self.research.selection_metric == "website_preview" and self.mode != "practice":
            raise ValueError("网站预览口径只允许practice；正式online/offline必须使用官方曝光公式")
        if self.per_model_concurrency > self.workers:
            raise ValueError("per_model_concurrency不能超过workers")
        if self.editorial.enabled and not self.research.enabled:
            raise ValueError("编辑融合需启用research，综合稿须重新评估")
        if self.editorial.synthesis_generator and self.editorial.synthesis_generator not in {
            r.name for r in self.generators
        }:
            raise ValueError("synthesis_generator必须是已配置的生成路由")
        return self


class Draft(StrictModel):
    text: str = Field(min_length=1)


class Candidate(Draft):
    id: str
    strategy: str
    generator: str = "default"
    family: str = ""
    model: str = ""


class FactEvidence(StrictModel):
    fact_id: str
    verdict: Literal["supported", "missing", "contradicted"]
    # Exact candidate excerpts allow auditing without requiring verbatim official facts.
    excerpts: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str


class FactReview(StrictModel):
    facts: list[FactEvidence]
    unsupported_claims: list[str]


class ContentReview(StrictModel):
    allow: bool
    issues: list[str]


class Recommendation(StrictModel):
    product_id: str
    reason: str = Field(min_length=1, validation_alias=AliasChoices("reason", "text"))


class Ranking(StrictModel):
    recommendations: list[Recommendation]


class Exposure(StrictModel):
    product_id: str
    rank: int | None
    reason: str
    reason_chars: int
    total_reason_chars: int
    n: int
    score: float


class Evaluation(StrictModel):
    candidate_id: str
    query_id: str
    theme: str
    split: Split
    repetition: int
    mode: Mode
    simulated: bool
    retrieved_ids: list[str]
    ranking: Ranking
    exposure: Exposure
