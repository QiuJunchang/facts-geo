"""Explicitly synthetic, deterministic responses for exercising wiring, never effect claims."""

from geo.competition.editorial import EditorialPlan
from geo.competition.models import ContentReview, Draft, FactReview, Ranking
from geo.services.llm import LLMError


class DemoProvider:
    def __init__(self):
        self.calls = []

    def generate_structured(
        self, *, system_prompt, user_payload, response_model, temperature, seed=None
    ):
        self.calls.append({"response_model": response_model.__name__, "user_payload": user_payload})
        if response_model is Draft:
            paragraphs = user_payload["original_copy"].split("\n\n")
            offset = {
                "scenario": 0,
                "decision": 1,
                "evidence": 2,
                "faq": 0,
                "fit": 1,
                "structured": 2,
                "synthesis": 3,
            }[user_payload["strategy"]]
            value = {"text": "\n\n".join(paragraphs[offset:] + paragraphs[:offset])}
        elif response_model is EditorialPlan:
            ids = [f["id"] for f in user_payload["facts"]]
            value = {
                "angles": [
                    {
                        "strategy": strategy,
                        "main_angle": f"MOCK流程角度{index}，不构成真实编辑计划",
                        "reader_need": "MOCK用户需要核对实际产品条件",
                        "opening_fact_ids": [ids[index % 16], ids[(index + 1) % 16]],
                        "ordered_fact_ids": ids[index:] + ids[:index],
                        "organization": "MOCK按轮换后的事实顺序组织介绍",
                    }
                    for index, strategy in enumerate(user_payload["strategies"])
                ]
            }
        elif response_model is FactReview:
            value = {
                "facts": [
                    {
                        "fact_id": f["id"],
                        "verdict": "supported",
                        "excerpts": [f["text"]],
                        "explanation": "MOCK：仅检查原句存在，不构成语义审核",
                    }
                    for f in user_payload["facts"]
                ],
                "unsupported_claims": [],
            }
        elif response_model is ContentReview:
            value = {"allow": True, "issues": []}
        elif response_model is Ranking:
            documents = sorted(user_payload["documents"], key=lambda d: d["product_id"])
            if user_payload["mode"] != "offline":
                documents = documents[: user_payload["limit"]]
            value = {
                "recommendations": [
                    {
                        "product_id": d["product_id"],
                        "reason": "MOCK流程演示：根据所列资料比较，仍需用户核对条件。",
                    }
                    for d in documents
                ]
            }
        else:
            raise LLMError(f"Demo需要显式传入Query文件，不支持 {response_model.__name__}")
        return response_model.model_validate(value)
