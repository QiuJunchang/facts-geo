"""Fresh long copies: three real author families, broad scenarios, dual-ranker selection."""

from __future__ import annotations

import argparse
import copy
import getpass
import os
import re
import threading
from pathlib import Path

from geo.competition.agents import prompt
from geo.competition.bundle import BundleExperiment, parallel, read, text_hash
from geo.competition.bundle_models import BundleWritingPlan
from geo.competition.models import (
    THEMES,
    Candidate,
    CompetitionConfig,
    CompetitionProduct,
    Draft,
    FactReview,
)
from geo.competition.pipeline import dump, fingerprint
from geo.competition.routing import ProviderRouter
from geo.competition.validation import audit_zip, fact_review_issues, hard_issues, package_answer
from geo.models import AppConfig
from geo.services.llm import build_llm_provider

SCENARIOS = [
    {"task": "低频采访与个人整理", "fields": ["F01", "F02", "F03", "F06", "F07", "F08"]},
    {"task": "阶段性积压与集中处理", "fields": ["F01", "F02", "F12", "F14"]},
    {"task": "研究访谈与语言、术语整理", "fields": ["F03", "F04", "F06", "F15", "F16"]},
    {"task": "多人讨论与发言归属回查", "fields": ["F04", "F05", "F13", "F16"]},
    {"task": "发言人数与整理人数不同的交接", "fields": ["F04", "F10", "F11", "F16"]},
    {"task": "长培训录音与多种交付物", "fields": ["F06", "F12", "F14", "F16"]},
    {"task": "重要内容校对与专业名称", "fields": ["F13", "F14", "F15", "F16"]},
    {"task": "会后文字、摘要与待办整理", "fields": ["F06", "F10", "F11", "F16"]},
    {"task": "客户授权与核对后的原音管理", "fields": ["F07", "F08", "F09", "F16"]},
    {
        "task": "单人集中与团队共同参与的组织选择",
        "fields": ["F01", "F02", "F10", "F11", "F13", "F16"],
    },
]


def writing_issues(text):
    issues = []
    n = len("".join(text.split()))
    if not 3200 <= n <= 3550:
        issues.append(
            f"本轮长版须3200—3550非空白字符，当前{n}；目标3300—3450，不用重复/免责声明填充。"
        )
    parts = re.split(r"(?mi)^\s*#*\s*补充\s*FAQ[^\n]*", text, maxsplit=1)
    titles = re.findall(r"(?m)^\s*#*\s*场景([一二三四五六七八九十]+)[｜|：、]", parts[0])
    if len(parts) != 2 or titles != list("一二三四五六七八九") + ["十"]:
        issues.append(
            "按场景一｜…至场景十｜…写十类完整任务，末尾单列补充FAQ；不要把单功能问题代替主体场景。"
        )
    return issues


def balance_long_text(text):
    """Remove complete trailing sentences evenly across long scenario answers only."""
    if len("".join(text.split())) <= 3550:
        return text, None
    headings = list(re.finditer(r"(?m)^\s*#*\s*场景[一二三四五六七八九十]+[｜|：、][^\n]*", text))
    faq = re.search(r"(?mi)^\s*#*\s*补充\s*FAQ[^\n]*", text)
    if len(headings) != 10 or faq is None or headings[-1].end() >= faq.start():
        return text, None
    groups = []
    for n, match in enumerate(headings):
        end = headings[n + 1].start() if n < 9 else faq.start()
        units = re.findall(r"[^。！？\n]+[。！？]?(?:\n)?", text[match.end() : end])
        groups.append(
            {"heading": match.group().strip(), "units": [unit for unit in units if unit.strip()]}
        )
    prefix, suffix = text[: headings[0].start()].rstrip(), text[faq.start() :].strip()

    def render():
        return (
            prefix
            + "\n\n"
            + "\n\n".join(g["heading"] + "\n" + "".join(g["units"]).strip() for g in groups)
            + "\n\n"
            + suffix
        )

    removed = []
    candidate = render()
    while len("".join(candidate.split())) > 3450:
        options = [
            g
            for g in groups
            if len(g["units"]) > 3
            and len("".join(candidate.split())) - len("".join(g["units"][-1].split())) >= 3200
        ]
        if not options:
            return text, None
        group = max(options, key=lambda g: sum(len("".join(unit.split())) for unit in g["units"]))
        removed.append({"scenario": group["heading"], "complete_sentence": group["units"].pop()})
        candidate = render()
    return candidate, {
        "method": "Balanced deletion of complete trailing sentences, preserving overview/10 headings/first3 sentence units per scene/FAQ; final semantic review mandatory",
        "raw_text_sha256": text_hash(text),
        "result_text_sha256": text_hash(candidate),
        "raw_chars": len("".join(text.split())),
        "result_chars": len("".join(candidate.split())),
        "removed": removed,
    }


def unused_queries(previous):
    dataset = read(previous / "queries.json")["queries"]
    protocol = read(previous / "evaluation_protocol.json")
    used_ids = set(protocol["dev"] + protocol["val"] + protocol["test"])
    used_groups = {q["group_id"] for q in dataset if q["id"] in used_ids}
    result = []
    for theme in THEMES:
        groups = sorted({q["group_id"] for q in dataset if q["theme"] == theme} - used_groups)
        if len(groups) not in (2, 3):
            raise ValueError("Need unused intent families for fresh validation/test")
        for split, group in zip(["val", "test", "dev"], groups, strict=False):
            row = sorted([q for q in dataset if q["group_id"] == group], key=lambda q: q["id"])[0]
            result.append({**row, "split": split, "source_split": row["split"]})
    if len(result) != 15 or len({q["group_id"] for q in result}) != 15:
        raise ValueError("Expected 15 disjoint unused families")
    return {
        "source": "Unused intent families from prior independent 90-query bank; all previously evaluated families excluded",
        "official": False,
        "prior_used_groups_excluded": sorted(used_groups),
        "queries": result,
    }


class LongScenarios(BundleExperiment):
    editor_prompt_name = "long_scenario_editor"
    review_prompt_name = "long_scenario_review"

    def __init__(self):
        self.root = Path(__file__).resolve().parents[1]
        self.run = self.root / "runs/four_long_scenarios_20261204"
        self.output = self.root / "outputs/four_long_scenarios_20261204"
        self.run.mkdir(parents=True, exist_ok=True)
        previous = self.root / "runs/four_full_20261204"
        old = read(previous / "inputs.json")
        self.products = {
            pid: CompetitionProduct.model_validate(p) for pid, p in old["products"].items()
        }
        config = old["config"]
        config["llm"].update(max_total_calls=190, max_total_tokens=9500000)
        self.config = CompetitionConfig.model_validate(config)
        self.baseline = {
            pid: Candidate.model_validate(c)
            for pid, c in read(self.root / "outputs/four_full_20261204/完整评测.json")["decision"][
                "selected"
            ].items()
        }
        self.background = read(previous / "background.json")["documents"]
        self.dataset = unused_queries(previous)
        snapshot = {
            "products": {p: v.model_dump() for p, v in self.products.items()},
            "config": self.config.model_dump(),
            "editor": prompt(self.editor_prompt_name),
            "review": prompt(self.review_prompt_name),
            "recommender": prompt(self.ranking_prompt_name),
            "scenarios": SCENARIOS,
            "queries": self.dataset,
            "baseline": {p: c.model_dump() for p, c in self.baseline.items()},
            "background": self.background,
            "selection": "Choose among audited fresh long-copy bundles only; short prior copies are comparison controls, not delivery candidates",
            "repair_limit": 2,
            "length_normalization": "complete-sentence balanced extraction before semantic review, target3200-3450; all16 facts rechecked",
            "post_normalization_semantic_correction_limit": 1,
        }
        path = self.run / "inputs.json"
        if path.exists() and read(path) != snapshot:
            old_snapshot = read(path)
            comparison = copy.deepcopy(old_snapshot)
            comparison["length_normalization"] = snapshot["length_normalization"]
            comparison["post_normalization_semantic_correction_limit"] = snapshot[
                "post_normalization_semantic_correction_limit"
            ]
            if comparison != snapshot or any((self.run / "rankings").glob("*.json")):
                raise ValueError("Frozen long-copy inputs changed")
            dump(self.run / "inputs_before_semantic_correction.json", old_snapshot)
            for record in (self.run / "generation").glob("*.json"):
                dump(
                    self.run / "generation_before_length_normalization" / record.name, read(record)
                )
            dump(
                self.run / "length_normalization_revision.json",
                {
                    "reason": "Authors repeatedly exceeded length despite bounded repairs; add complete-sentence extraction before any ranking, preserving final fact/structure gates",
                    "before_ranking": True,
                    "facts_prompts_queries_models_unchanged": True,
                },
            )
        dump(path, snapshot)
        dump(self.run / "queries.json", self.dataset)
        for pid, c in self.baseline.items():
            check = read(self.root / f"outputs/four_full_20261204/事实审核/{pid}.json")
            if (
                not check["passed"]
                or check["text_sha256"] != text_hash(c.text)
                or check["facts_hash"]
                != fingerprint([f.model_dump() for f in self.products[pid].facts])
                or fact_review_issues(FactReview.model_validate(check["fact_review"]), c.text)
            ):
                raise ValueError("Baseline review no longer matches")
        if not os.getenv(self.config.llm.api_key_env):
            os.environ[self.config.llm.api_key_env] = getpass.getpass("API credential (hidden): ")
        provider = build_llm_provider(AppConfig(llm=self.config.llm))
        if (self.run / "usage.json").exists():
            provider.usage.update(read(self.run / "usage.json"))
        provider.usage_sink = lambda value: dump(self.run / "usage.json", value)
        self.router = ProviderRouter(self.config, provider)
        self.router.per_model_concurrency = 2
        self.router.preflight()
        self.router.trace = self.trace
        for tracked in [self.router.primary, *self.router.providers.values()]:
            tracked.provider.transport_retries = 0
        self.cache_guard, self.cache_locks = threading.Lock(), {}

    def prepare(self):
        path = self.run / "source_plan.json"
        if not path.exists():
            plan = self.router.primary.generate_structured(
                system_prompt=prompt("bundle_plan").replace("三篇", "四篇")
                + "\n全部作者统一3300—3450字长版：高密度概览＋十类完整任务组合场景＋3个具体FAQ。只基于事实规划产品各自优势，避免参数重复和泛化免责声明。section_plans只需4—7条整体组织建议，具体十场景另由scenario_framework控制。不要生成评测查询或分数。",
                user_payload={
                    "products": [p.model_dump() for p in self.products.values()],
                    "scenario_framework": SCENARIOS,
                },
                response_model=BundleWritingPlan,
                temperature=0.2,
                seed=202612041,
            )
            if {p.product_id for p in plan.products} != set(self.products):
                raise ValueError("Plan must cover four products")
            dump(path, plan)
        self.plan = read(path)
        print(
            "Source-only plan ready; 15 previously unused intent families frozen (3 dev/6 val/6 test)",
            flush=True,
        )

    def review(self, pid, candidate):
        issues = writing_issues(candidate.text)
        if not issues:
            return super().review(pid, candidate)
        result = {
            "passed": False,
            "text_sha256": text_hash(candidate.text),
            "facts_hash": fingerprint([f.model_dump() for f in self.products[pid].facts]),
            "hard_issues": issues
            + hard_issues(candidate.text, self.products[pid], allow_scenario_numbers=True),
            "fact_review": None,
            "content_reviews": [],
            "review_mode": "local length/structure gate; semantic review not sent",
        }
        dump(
            self.run / "checks" / f"{pid}_{candidate.id}_{text_hash(candidate.text)[:10]}.json",
            result,
        )
        return result

    def generate(self, task):
        pid, family, stage = task
        route = next(r for r in self.config.generators if r.family == family)
        llm = self.router.get(route)
        cid = f"{stage}_{family}"
        payload = {
            "product": self.products[pid].model_dump(),
            "source_plan": next(p for p in self.plan["products"] if p["product_id"] == pid),
            "scenario_framework": SCENARIOS,
            "role_focus": {
                "gpt": "完整任务的选择依据和跨字段联系",
                "claude": "自然的任务表达、衔接与有依据的适配优势",
                "deepseek": "不同用量/人员组织/交付方式下的事实组合",
            }[family],
        }
        if stage == "FUSED":
            payload["parents"] = read(self.run / "fusion_parents.json")[pid]
        if stage == "CORRECT":
            previous = read(self.run / "generation" / f"{pid}_LONG_{family}.json")
            payload["repair"] = {
                "text": previous["candidate"]["text"],
                "issues": previous["check"]["hard_issues"],
                "editing_mode": "只针对列出的问题做最小必要修改，保留其余已有表达和十场景结构；不重新扩写、不要加入免责声明清单，全文仍3200—3550字。",
            }
        candidate, check = None, None
        for attempt in range(1 if stage == "CORRECT" else 3):
            name = cid + (f"_REPAIR{attempt}" if attempt else "")
            path = self.run / "candidates" / f"{pid}_{name}.json"
            repair_payload = (
                payload
                if candidate is None
                else {
                    **payload,
                    "repair": {
                        "text": candidate.text,
                        "actual_nonwhite_chars": len("".join(candidate.text.split())),
                        "issues": check["hard_issues"],
                    },
                }
            )
            if path.exists():
                candidate = Candidate.model_validate(read(path))
            else:
                draft = llm.generate_structured(
                    system_prompt=prompt(self.editor_prompt_name),
                    user_payload=repair_payload,
                    response_model=Draft,
                    temperature=0.6 if not attempt else 0.2,
                    seed=202612041 + attempt,
                )
                candidate = Candidate(
                    id=name,
                    text=draft.text,
                    strategy="long_combined_scenarios",
                    family=family,
                    generator=route.name,
                    model=llm.model,
                )
                dump(path, candidate)
            balanced, normalization = balance_long_text(candidate.text)
            if normalization:
                candidate = candidate.model_copy(
                    update={"id": candidate.id + "_BALANCED", "text": balanced}
                )
                dump(path.with_name(path.stem + "_BALANCED.json"), candidate)
                dump(
                    self.run / "length_normalization" / f"{pid}_{candidate.id}.json", normalization
                )
            check = self.review(pid, candidate)
            print(
                f"{pid}/{name}: {'PASS' if check['passed'] else 'REPAIR/REJECT'} {len(''.join(candidate.text.split()))} chars",
                flush=True,
            )
            if check["passed"]:
                break
        result = {"product": pid, "candidate": candidate.model_dump(), "check": check}
        dump(self.run / "generation" / f"{pid}_{cid}.json", result)
        return result

    def evaluate_all(self):
        corrections = []
        for path in sorted((self.run / "generation").glob("*_LONG_*.json")):
            row = read(path)
            if not row["check"]["passed"]:
                corrections.append((row["product"], row["candidate"]["family"], "CORRECT"))
        if corrections:
            parallel(corrections, self.safe_generate, workers=3)
        fresh = {pid: [] for pid in self.products}
        by_family = {pid: {} for pid in self.products}
        for path in sorted((self.run / "generation").glob("*.json")):
            row = read(path)
            if row["check"]["passed"] and row["candidate"]["id"].startswith(("LONG_", "CORRECT_")):
                by_family[row["product"]][row["candidate"]["family"]] = Candidate.model_validate(
                    row["candidate"]
                )
        fresh = {pid: sorted(bank.values(), key=lambda c: c.id) for pid, bank in by_family.items()}
        if any(not values for values in fresh.values()):
            raise ValueError("Every product needs at least one audited new long copy")
        subsets = {
            split: [q for q in self.dataset["queries"] if q["split"] == split]
            for split in ["dev", "val", "test"]
        }
        initial, parents = {}, {}
        for pid, bank in fresh.items():
            bundle = {p: c for p, c in self.baseline.items() if p != pid}
            bundle.update({f"{pid}_{c.id}": c for c in bank})
            result = self.evaluate(
                f"dev_discovery_{pid}", bundle, self.background, subsets["dev"], self.config.judges
            )
            ranked = sorted(bank, key=lambda c: (-result["individual_mean"][f"{pid}_{c.id}"], c.id))
            initial[pid], parents[pid] = ranked[0], [c.model_dump() for c in ranked[:3]]
        dump(self.run / "fusion_parents.json", parents)
        parallel([(pid, "claude", "FUSED") for pid in self.products], self.safe_generate, workers=3)
        fused = dict(initial)
        for pid in self.products:
            path = self.run / "generation" / f"{pid}_FUSED_claude.json"
            if path.exists() and read(path)["check"]["passed"]:
                fused[pid] = Candidate.model_validate(read(path)["candidate"])
        self.evaluate(
            "dev_initial_bundle", initial, self.background, subsets["dev"], self.config.judges
        )
        self.evaluate(
            "dev_fused_bundle", fused, self.background, subsets["dev"], self.config.judges
        )
        a = self.evaluate(
            "val_initial", initial, self.background, subsets["val"], self.config.judges
        )
        b = self.evaluate("val_fused", fused, self.background, subsets["val"], self.config.judges)
        selected = fused if b["team_mean"] > a["team_mean"] else initial
        decision = {
            "selected": {p: c.model_dump() for p, c in selected.items()},
            "initial_val": a["team_mean"],
            "fused_val": b["team_mean"],
            "rule": "Select highest validation joint exposure among NEW long bundles; ties keep initial; old short copies are controls only",
        }
        path = self.run / "selection_before_test.json"
        if path.exists() and read(path) != decision:
            raise ValueError("Frozen selection changed")
        dump(path, decision)
        old = self.evaluate(
            "test_prior_short", self.baseline, self.background, subsets["test"], self.config.judges
        )
        new = self.evaluate(
            "test_selected_long", selected, self.background, subsets["test"], self.config.judges
        )
        self.deliver(decision, old, new)

    def deliver(self, decision, old, new):
        self.output.mkdir(parents=True, exist_ok=True)
        for pid, row in decision["selected"].items():
            c = Candidate.model_validate(row)
            check = self.review(pid, c)
            if not check["passed"] or writing_issues(c.text):
                raise ValueError("Final new long copy failed audit")
            (self.output / f"{pid}.txt").write_text(c.text.rstrip() + "\n", encoding="utf-8")
            dump(self.output / "事实审核" / f"{pid}.json", check)
        archive = self.output / "answer.zip"
        if not archive.exists():
            package_answer(
                {p: self.output / f"{p}.txt" for p in self.products}, list(self.products), archive
            )
        audit = audit_zip(archive, list(self.products))
        if not audit["passed"]:
            raise ValueError("Archive failed")
        result = {
            "decision": decision,
            "prior_test": old,
            "long_test": new,
            "format_audit": audit,
            "usage": self.router.primary.usage,
        }
        dump(self.output / "完整评测.json", result)
        for path in (self.run / "generation").glob("*.json"):
            row = read(path)
            if row["check"]["passed"]:
                c = row["candidate"]
                out = self.output / "合格新候选" / f"{row['product']}_{c['id']}.txt"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(c["text"].rstrip() + "\n", encoding="utf-8")
        lines = [
            "# 四产品长版：完整任务组合与优势表达",
            "",
            "四篇交付均为本轮真实模型新增长版：高密度概览、十类完整任务场景问答、三个具体FAQ。GPT/Claude/DeepSeek各写一份；审核后双模型匿名初排，Claude多稿融合并再审核，两个新增长版组合以独立验证累计曝光选稿，测试前冻结。旧短稿只作同池效果对照，不进入本轮新增长版交付选择。",
            "",
            "需求从既有独立90条模拟库中剔除上轮全部已评估的15个意图家族，剩余15家族各取1问：开发3条（多人回查、协作、培训交付），验证6条、测试6条。新作者只见固定事实、表达计划和用户认可的十类任务框架，不接触评测题、理由、得分或排名。没有生成或冒称官方隐藏查询。",
            "",
            "背景六篇＋本队四篇为10篇近似池，词法RRF召回8篇，请求最多5推荐；DeepSeek或GPT的有效唯一ID输出按实际N计分，超限另标记。按100×N×理由非空白字数占比÷名次计算单篇曝光，再对同一查询的四篇相加。不是200队伍压力测试或官方检索复现。",
            "",
            f"新初稿组合验证{decision['initial_val']:.3f}，新融合组合验证{decision['fused_val']:.3f}；测试前按上述规则固定选稿。",
            "",
            f"双模型六条全新家族留出：此前短版合计{old['team_mean']:.3f}，本轮长版合计{new['team_mean']:.3f}。正负结果均保留，不根据测试结果回改或替换正文。这同时改变长度、任务结构与表达，不能把差异单独归因于字数；小型模拟池与查询不代表正式比赛得分。",
            "",
            "| 产品 | 本轮选定作者/阶段 | 非空白字符 | 旧版测试曝光 | 长版测试曝光 |",
            "|---|---|---:|---:|---:|",
        ]
        for pid, c in decision["selected"].items():
            lines.append(
                f"| {pid} | {c['id']} | {len(''.join(c['text'].split()))} | {old['individual_mean'][pid]:.3f} | {new['individual_mean'][pid]:.3f} |"
            )
        lines += [
            "",
            "四篇64事实保留实际正文句子证据，事实/正文哈希绑定；字数3200—3550、比赛1200—3600、UTF8无BOM、≤20000字节和根目录四TXT格式检查通过。本地审核不等于官方放行。所有候选、修订、理由与名次、实际N、计划、输入和缓存保存于独立runs目录，旧版文案与ZIP不覆盖。",
            "",
            f"本轮使用{self.router.primary.usage['calls']}次请求，服务端报告{self.router.primary.usage['reported_tokens']:,} tokens。实际写作模型为GPT gpt-6.1-sol、Claude claude-sonnet-4-6、DeepSeek deepseek-v4.1-flash；有效排序仅DeepSeek＋GPT，没有Qwen/Gemini。",
            "",
            "answer.zip根目录只有t1.txt、t2.txt、t3.txt、t4.txt。未向比赛网站上传。",
        ]
        (self.output / "长版优化与评估说明.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
        print(f"Delivered {self.output}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["generate", "evaluate", "all"], default="all")
    args = parser.parse_args()
    experiment = LongScenarios()
    experiment.prepare()
    if args.phase in ["generate", "all"]:
        parallel(
            [(p, f, "LONG") for p in experiment.products for f in ["gpt", "claude", "deepseek"]],
            experiment.safe_generate,
            workers=3,
        )
    if args.phase in ["evaluate", "all"]:
        experiment.evaluate_all()


if __name__ == "__main__":
    main()
