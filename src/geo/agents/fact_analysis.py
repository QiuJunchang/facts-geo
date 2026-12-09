from __future__ import annotations

from geo.models import AppConfig, Fact, FactList, Product
from geo.services.evidence import supported
from geo.services.llm import LLMProvider
from geo.services.prompting import PromptLibrary


class FactAnalysisAgent:
    """Extracts product facts and nothing else."""

    def __init__(
        self,
        *,
        llm: LLMProvider,
        prompts: PromptLibrary,
        config: AppConfig,
    ) -> None:
        self.llm = llm
        self.prompts = prompts
        self.config = config

    def run(self, product: Product) -> list[Fact]:
        if product.facts:
            return [
                fact.model_copy(update={"source_span": fact.source_span or fact.text}, deep=True)
                for fact in product.facts
            ]
        if not product.facts_text:
            raise ValueError("product must provide facts_text or structured facts")
        result = self.llm.generate_structured(
            system_prompt=self.prompts.load("fact_analysis"),
            user_payload={
                "product": product.model_dump(
                    include={"product_id", "name", "category", "facts_text", "required_fact_ids"}
                )
            },
            response_model=FactList,
            temperature=self.config.llm.temperature,
            seed=self.config.llm.seed,
        )
        if result.product_id != product.product_id:
            raise ValueError("fact analysis product_id does not match product")
        if not result.facts:
            raise ValueError("fact analysis produced no facts")
        ids = [fact.id for fact in result.facts]
        if len(ids) != len(set(ids)):
            raise ValueError("fact ids must be unique")
        missing = set(product.required_fact_ids) - set(ids)
        if missing:
            raise ValueError(f"required facts not found: {sorted(missing)}")
        for fact in result.facts:
            if not supported(fact.text, [product.facts_text]):
                raise ValueError(f"fact {fact.id} has no verbatim source evidence")
            fact.source_span = fact.text
        return result.facts
