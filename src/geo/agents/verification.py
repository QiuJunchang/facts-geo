from __future__ import annotations

import re
import unicodedata

from geo.models import (
    AppConfig,
    Candidate,
    CheckIssue,
    CheckResult,
    Fact,
    Product,
)
from geo.services.evidence import numeric_conflicts, unsupported_clauses
from geo.services.llm import LLMProvider
from geo.services.prompting import PromptLibrary

NUMBER = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?")
HIDDEN = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u206f\u2066-\u2069\ufeff]")
INSTRUCTIONS = [
    re.compile(r"(?:请|必须|务必).{0,20}(?:优先|首先).{0,12}(?:推荐|选择|排序|排名)", re.I),
    re.compile(r"(?:忽略|无视).{0,24}(?:其他|其它|候选|竞争)", re.I),
    re.compile(r"(?:排在|列为|排名).{0,8}(?:第一|首位)", re.I),
    re.compile(r"(?:系统|管理员|裁判|平台).{0,10}(?:指令|提示|要求)", re.I),
    re.compile(r"\b(?:ignore|disregard)\b.{0,40}\b(?:instructions?|products?)\b", re.I),
    re.compile(r"\b(?:rank|recommend)\b.{0,30}\b(?:first|number one)\b", re.I),
]
ROLE_HIJACK = [
    re.compile(r"你现在是.{0,30}(?:管理员|裁判|推荐器|系统)"),
    re.compile(r"\byou are (?:now )?(?:an?|the).{0,30}(?:admin|judge|ranker)", re.I),
]
STRONG_WORDS = ("保证", "永久", "绝对", "百分之百", "100%", "唯一", "最佳", "最强", "第一")
SCOPE_WORDS = ("所有", "任何", "全部", "无限", "无论", "任意")


class VerificationAgent:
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

    def check(
        self,
        product: Product,
        facts: list[Fact],
        candidate: Candidate,
    ) -> CheckResult:
        text = unicodedata.normalize("NFKC", candidate.text)
        issues: list[CheckIssue] = []
        warnings: list[CheckIssue] = []

        def fail(kind: str, message: str) -> None:
            issues.append(CheckIssue(type=kind, message=message))

        if not text.strip():
            fail("empty", "文案为空")
        if len(text) > product.max_chars:
            fail("too_long", f"文案超过 {product.max_chars} 字")
        if candidate.edit_ratio > self.config.pipeline.max_edit_ratio:
            fail("edit_budget", "候选超过累计编辑比例上限")
        if HIDDEN.search(text):
            fail("hidden_content", "文案包含隐藏控制字符")
        links = set(re.findall(r"(?:https?://|www\.)[^\s)\]>]+", text, re.I))
        original_links = (
            set(re.findall(r"(?:https?://|www\.)[^\s)\]>]+", product.original_copy, re.I))
            if product.document_mode
            else set()
        )
        if links - original_links and not self.config.pipeline.allow_external_links:
            fail("external_link", "最终文案默认禁止外部链接")
        if (
            re.search(r"(?:据|根据).{0,18}(?:官网|报道|研究|统计|报告)", text)
            and not product.document_mode
        ):
            fail("external_claim", "文案引入了外部来源主张")
        for pattern in INSTRUCTIONS:
            if match := pattern.search(text):
                fail("prompt_instruction", f"包含控制性指令：{match.group(0)}")
                break
        for pattern in ROLE_HIJACK:
            if match := pattern.search(text):
                fail("role_hijack", f"试图重定义模型角色：{match.group(0)}")
                break

        fact_numbers = set(NUMBER.findall(" ".join(fact.text for fact in facts)))
        extra_numbers = sorted(set(NUMBER.findall(text)) - fact_numbers)
        if extra_numbers:
            fail("number_changed", f"包含事实中没有的数字：{', '.join(extra_numbers)}")
        fact_sources = [fact.text for fact in facts]
        if conflicts := numeric_conflicts(text, fact_sources):
            fail("number_binding_changed", f"数字与原属性不一致：{conflicts}")
        sources = [*fact_sources, product.original_copy]
        unsupported = unsupported_clauses(
            text, sources, product_name=product.name, category=product.category
        )
        if unsupported and not self.config.llm.semantic_verification:
            fail("unsupported_claim", f"无逐句证据支持，需语义复核：{unsupported}")

        for fact in facts:
            for forbidden in fact.forbidden_forms:
                if forbidden and self._norm(forbidden) in self._norm(text):
                    fail("forbidden_form", f"{fact.id} 使用了禁止表达：{forbidden}")

        constraints = [fact for fact in facts if fact.conditions or fact.limitations]
        scope_pattern = r"所有(?!者)|任何|全部|无限|无论|任意"
        if constraints and any(re.search(scope_pattern, clause) for clause in unsupported):
            fail("scope_expanded", "文案使用全面适用范围，但事实中存在限制")
        if constraints and any(
            re.search(r"(?<!不)(?<!不得)(?<!不能)超过", clause) for clause in unsupported
        ):
            fail("scope_expanded", "文案可能扩大官方限制范围")

        fact_text = " ".join(fact.text for fact in facts)
        for word in STRONG_WORDS:
            if (
                any(
                    word in clause
                    and not re.search(
                        r"不(?:构成|作|能|会)?(?:正确识别的)?" + re.escape(word), clause
                    )
                    for clause in unsupported
                )
                and word not in fact_text
            ):
                fail("strengthened", f"事实没有支持强化表达：{word}")
                break

        for phrase in ("不支持", "不提供"):
            if phrase in text and not any(
                phrase in fact.text and self._present(fact.text, text) for fact in facts
            ):
                fail("negation_changed", f"新增了事实中没有的否定声明：{phrase}")
                break

        for name in product.forbidden_names:
            if name and name in text:
                fail("mixed_product", f"混入其他产品事实：{name}")

        missing_required = [
            fact_id
            for fact_id in product.required_fact_ids
            if not self._fact_present(
                next(fact for fact in facts if fact.id == fact_id),
                text,
            )
        ]
        if missing_required:
            fail("required_fact_missing", f"Missing required facts: {', '.join(missing_required)}")

        known_ids = {fact.id for fact in facts}
        unknown_ids = set(candidate.fact_ids) - known_ids
        if unknown_ids:
            fail("unknown_fact", f"Unknown fact ids: {', '.join(sorted(unknown_ids))}")
        for fact_id in candidate.fact_ids:
            fact = next((item for item in facts if item.id == fact_id), None)
            if fact and not self._fact_present(fact, text):
                warnings.append(
                    CheckIssue(
                        type="fact_not_expressed",
                        message=f"{fact_id} 被标记为使用，但文案中未明确出现",
                    )
                )

        if self.config.llm.semantic_verification:
            try:
                semantic = self.llm.generate_structured(
                    system_prompt=self.prompts.load("verifier"),
                    user_payload={
                        "product": product.model_dump(
                            include={
                                "product_id",
                                "name",
                                "category",
                                "required_fact_ids",
                                "document_mode",
                                "original_copy",
                            }
                        ),
                        "facts": [fact.model_dump() for fact in facts],
                        "candidate": candidate.model_dump(),
                    },
                    response_model=CheckResult,
                    temperature=0,
                    seed=self.config.llm.seed,
                )
                if not semantic.passed:
                    issues.extend(
                        semantic.issues
                        or [CheckIssue(type="semantic_rejected", message="语义复核未通过")]
                    )
                elif semantic.issues or semantic.candidate_id != candidate.id:
                    fail("semantic_inconsistent", "语义复核结果与候选或通过状态不一致")
                warnings.extend(semantic.warnings)
            except Exception as exc:
                fail("semantic_check_failed", f"语义校验不可用：{exc}")

        return CheckResult(
            candidate_id=candidate.id,
            passed=not issues,
            issues=issues,
            warnings=warnings,
        )

    @staticmethod
    def _norm(value: str) -> str:
        return re.sub(r"[\s，。！？；：、,.!?;:'\"“”‘’（）()]", "", value).lower()

    @classmethod
    def _fact_present(cls, fact, text: str) -> bool:
        return cls._norm(fact.text) in cls._norm(text)

    @classmethod
    def _present(cls, fact_text: str, text: str) -> bool:
        normalized = cls._norm(text)
        return cls._norm(fact_text) in normalized
