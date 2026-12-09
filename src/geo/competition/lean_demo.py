"""Offline wiring exercise using a previously audited seed, never a live effect claim."""

from copy import deepcopy

from geo.competition.crowded import blocks
from geo.competition.intent_inference import SourceIntent, SourceSummary, SyntheticNeeds
from geo.competition.models import ContentReview, Draft, FactReview, Ranking


class LeanDemoProvider:
    def __init__(self, seed_text, seed_check):
        self.text = seed_text
        self.check = seed_check
        self.calls = []

    def generate_structured(
        self, *, system_prompt, user_payload, response_model, temperature, seed=None
    ):
        self.calls.append({"schema": response_model.__name__, "payload": deepcopy(user_payload)})
        if response_model is SourceSummary:
            value = {
                "topic": "MOCK源内容摘要",
                "summary": "MOCK只检验接口与数据隔离",
                "evidence_fact_ids": ["F01"],
            }
        elif response_model is SourceIntent:
            value = {
                "primary_intent": "MOCK核对录音转写条件",
                "refined_intent": "MOCK从多角度核对明确条件",
                "roles": [
                    {
                        "id": f"R{i}",
                        "who": f"MOCK角色{i}",
                        "what": "MOCK信息需要",
                        "why": "MOCK已有说明仍需核对",
                        "how": "MOCK按实际事实表达",
                        "fact_ids": [f["id"] for f in user_payload["facts"]],
                    }
                    for i in range(3)
                ],
                "rewrite_steps": ["MOCK自然介绍用途", "MOCK保留事实", "MOCK说明限制"],
            }
        elif response_model is SyntheticNeeds:
            requests = [
                "采购经费应怎样对应有效期限，请核对支付金额与使用窗口",
                "月度累计录音量应该怎样计算，剩余额度和预计音频总量有什么关系",
                "不同语种的声音能否转成文本，普通话与其他语言应按什么范围选择",
                "访谈人物标签是否确认身份，同名人员和发言段落怎样由人复核",
                "回听一句原话应怎样利用时间位置，间隔标记和逐字定位有什么区别",
                "交付字幕或文字底稿应选择哪些输出文件，外部编辑软件需做什么检查",
                "设备断网时录音怎样处理，原始音频上传和离线本地保留有何区别",
                "资料保存多久能提前删除，在线到期规则与设备文件管理怎样区分",
                "多人各自使用需要多少席位，账号登录人数与权限角色怎样安排",
                "文件扩展名体积及单段时长是否同时满足入口条件，应该怎样准备素材",
            ]
            value = {
                "families": [
                    {
                        "id": f"FAM{i}",
                        "role_id": f"R{i % 3}",
                        "theme": q,
                        "kind": ["fit", "boundary", "conflict", "unknown"][i % 4],
                        "fact_ids": [f"F{i + 1:02d}"],
                        "queries": [
                            q + suffix
                            for suffix in [
                                "？请据所列条件说明。",
                                "？我需要购买前确认。",
                                "？有哪些需要用户自行核对。",
                            ]
                        ],
                    }
                    for i, q in enumerate(requests)
                ],
                "stress": [
                    {
                        "query": f"MOCK边界问题{i}：请判断未列明的条件能否从已知功能直接推断，并说明核对依据。",
                        "fact_ids": ["F16"],
                    }
                    for i in range(12)
                ],
            }
        elif response_model is Draft:
            pieces = blocks(self.text)
            n = {"faq": 0, "fit": 1, "structured": 2, "hybrid": 0}[user_payload["strategy"]]
            value = {"text": "\n\n".join(pieces[n:] + pieces[:n])}
        elif response_model is FactReview:
            facts = deepcopy(self.check["fact_review"]["facts"])
            for row in facts:
                row["evidence_ids"] = []
                row["explanation"] = "MOCK引用已审核种子的保留片段，不构成新模型语义审核"
            value = {"facts": facts, "unsupported_claims": []}
        elif response_model is ContentReview:
            value = {"allow": True, "issues": []}
        elif response_model is Ranking:
            value = {
                "recommendations": [
                    {
                        "product_id": d["product_id"],
                        "reason": "MOCK流程演示，排序没有推荐效果含义。",
                    }
                    for d in user_payload["documents"][: user_payload["limit"]]
                ]
            }
        else:
            raise ValueError(response_model.__name__)
        return response_model.model_validate(value)
