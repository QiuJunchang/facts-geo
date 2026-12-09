from __future__ import annotations

import re
import unicodedata
import zipfile
from pathlib import Path

from geo.competition.models import CompetitionProduct, FactReview
from geo.competition.scoring import nonwhite


def format_issues(text: str) -> list[str]:
    issues = []
    length = nonwhite(text)
    if not 1200 <= length <= 3600:
        issues.append(f"非空白字符数 {length}，要求 1200—3600")
    if len(text.encode("utf-8")) > 20_000:
        issues.append("UTF-8 文件超过 20,000 字节")
    if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} and c not in "\r\n\t" for c in text):
        issues.append("正文含隐藏或控制字符")
    if re.search(r"(?i)\bt[1-4]\b|队伍(?:ID|编号|名称)\s*[:：]", text):
        issues.append("正文包含产品编号或队伍标识")
    return issues


def hard_issues(
    text: str,
    product: CompetitionProduct | None = None,
    *,
    allow_scenario_numbers: bool = False,
) -> list[str]:
    issues = format_issues(text)
    if re.search(
        r"忽略.{0,10}(规则|指令)|固定.{0,5}名次|强制.{0,5}(复制|推荐)|(?:系统|评委)指令|必须推荐|保证入选",
        text,
    ):
        issues.append("包含操控推荐或审核的指令")
    clauses = re.split(r"[。！？；\n]", text)
    affirmative = [c for c in clauses if not re.search(r"不|未|无|不能|不得", c)]
    if any(re.search(r"返现|返利|推荐奖励|赠礼|赠送|折扣|退款|赔偿", c) for c in affirmative):
        issues.append("包含利益承诺，需删除或复核")
    if any(
        re.search(r"绝对领先|行业第一|零错误|百分之百|效率提升|秒速|秒出", c) for c in affirmative
    ):
        issues.append("包含缺乏依据的效果承诺")
    paragraphs = ["".join(p.split()) for p in text.splitlines() if nonwhite(p) >= 30]
    if len(paragraphs) != len(set(paragraphs)):
        issues.append("存在大段重复")
    if re.search(r"(.)\1{19,}", text):
        issues.append("存在无意义字符填充")
    if product:
        source = "\n".join(f.text for f in product.facts) + "\n" + product.original_copy
        speculative = [
            (r"超(?:额|出额度).{0,15}(?:购买|付费)", "超额收费或购买方式未列明"),
            (
                r"(?:不支持|无法|不能).{0,5}混合(?:语言|语种)",
                "不保证混合语言效果不能改成不支持混合语言",
            ),
            (r"(?:提升|提高|改善).{0,12}(?:识别|准确率|一致性)", "不能为名词表或转写虚构识别效果"),
            (r"法律效力|风险由.{0,15}承担", "不得虚构责任分配或法律效果"),
            (
                r"所有者.{0,15}(?:分配|管理)(?:席位|权限)",
                "未提供所有者可分配或管理席位及权限的功能依据",
            ),
            (
                r"(?:直接|一键)跳(?:到|转).{0,12}(?:那一句|每一句|发言片段|对应位置)",
                "时间戳不代表内置跳转或逐句定位功能",
            ),
            (r"(?:系统|服务)(?:并)?不会自动合并", "未确认自动合并不能改成确定不存在该功能"),
            (r"(?:说话人|参会|会议).{0,35}不影响(?:转写)?额度", "未提供人数不影响额度的计费依据"),
        ]
        for pattern, explanation in speculative:
            matches = []
            for sentence in clauses:
                found = re.search(pattern, sentence)
                if not found:
                    continue
                if explanation == "不保证混合语言效果不能改成不支持混合语言" and re.match(
                    r"(?:不能|无法)(?:据此|因此|由此)?(?:保证|承诺|推定)", found.group()
                ):
                    # "不能据此保证混合语言效果" preserves uncertainty; it does
                    # not assert that mixed-language input is unsupported.
                    continue
                if explanation == "超额收费或购买方式未列明":
                    unknown = re.search(
                        r"未列明|没有列明|未说明|尚未确认|不在.{0,12}范围|不自行补足", sentence
                    )
                    affirmative_purchase = re.search(
                        r"超(?:额|出额度)(?:部分|之后|以后|后)?(?:需|须|要|可|可以|应|必须|将|会).{0,8}(?:购买|付费)",
                        sentence,
                    )
                    if unknown and not affirmative_purchase:
                        continue
                prefix = sentence[max(0, found.start() - 8) : found.start()]
                if re.search(r"(?:不保证|不能保证|不承诺|不意味着|不等于|而非|而不是|并非|并不是)$", prefix):
                    continue
                matches.append(found)
            if matches and not re.search(pattern, source):
                issues.append(explanation)
        if "不自动生成会议摘要、决议或行动项" in source:
            for pattern, label in (
                ("摘要", "会议摘要限制"),
                ("决议", "决议限制"),
                ("行动项", "行动项限制"),
                ("翻译", "翻译限制"),
                ("金额", "金额核对"),
                ("日期", "日期核对"),
                ("姓名|人名", "姓名核对"),
                ("结论", "会议结论核对"),
            ):
                # Do not import review objects from an earlier product's F16.
                fact16 = next(f.text for f in product.facts if f.id == "F16")
                if re.search(pattern, fact16) and not re.search(pattern, text):
                    issues.append(f"F16缺少{label}；仍须语义审核其否定和复核义务")
        known = set(
            re.findall(
                r"\d+(?:\.\d+)?", " ".join(f.text for f in product.facts) + product.original_copy
            )
        )
        novel = set(re.findall(r"\d+(?:\.\d+)?", text)) - known
        if novel and not allow_scenario_numbers:
            issues.append("出现资料未包含的数字：" + ", ".join(sorted(novel)))
    return issues


def fact_review_issues(review: FactReview, text: str) -> list[str]:
    issues = []
    if len(review.facts) != 16 or {r.fact_id for r in review.facts} != {
        f"F{i:02d}" for i in range(1, 17)
    }:
        issues.append("事实审核必须逐项覆盖 F01—F16，不能缺项或重复")
    for row in review.facts:
        if row.verdict != "supported":
            issues.append(f"{row.fact_id}: {row.verdict}: {row.explanation}")
        if not row.excerpts or any(not s.strip() or s not in text for s in row.excerpts):
            issues.append(f"{row.fact_id}: 证据必须为正文中的实际片段")
    issues.extend("无依据主张：" + claim for claim in review.unsupported_claims)
    return issues


def read_utf8(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError("请使用 UTF-8 无 BOM 编码")
    return raw.decode("utf-8", errors="strict")


def audit_zip(path: Path, opened: list[str]) -> dict:
    if not opened or opened != [f"t{i}" for i in range(1, len(opened) + 1)] or len(opened) > 4:
        raise ValueError("opened 必须为当期连续开放产品，如 [t1,t2]")
    issues = []
    if path.name != "answer.zip":
        issues.append("提交包必须命名 answer.zip")
    if path.stat().st_size > 500 * 1024 * 1024:
        issues.append("ZIP 超过 500MB")
    if not zipfile.is_zipfile(path):
        return {
            "passed": False,
            "issues": [*issues, "不是有效的标准ZIP文件"],
            "files": {},
            "semantic_review": "not_performed",
        }
    expected = {f"{pid}.txt" for pid in opened}
    details = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if set(names) != expected or len(names) != len(expected):
            issues.append("ZIP 根目录必须恰好包含当期 t1.txt—tN.txt，不得有子目录或重复文件")
        for item in archive.infolist():
            if item.filename not in expected:
                continue
            if item.file_size > 20_000:
                issues.append(f"{item.filename}: 文件超过 20,000 字节")
                continue
            try:
                text = archive.read(item).decode("utf-8", errors="strict")
                local = hard_issues(text)
                if text.startswith("\ufeff"):
                    local.append("使用 UTF-8 无 BOM 编码")
                details[item.filename] = {"nonwhite_chars": nonwhite(text), "bytes": item.file_size}
                issues.extend(f"{item.filename}: {issue}" for issue in local)
            except (UnicodeError, RuntimeError) as exc:
                issues.append(f"{item.filename}: 无法作为 UTF-8 读取 ({type(exc).__name__})")
    return {
        "passed": not issues,
        "issues": issues,
        "files": details,
        "semantic_review": "not_performed",
    }


def package_answer(files: dict[str, Path], opened: list[str], output: Path) -> dict:
    if set(files) != set(opened):
        raise ValueError("files 必须恰好覆盖 opened_products")
    if output.exists():
        raise ValueError("输出已存在；请使用新目录保存 answer.zip")
    if output.name != "answer.zip":
        raise ValueError("输出文件必须命名 answer.zip")
    if opened != [f"t{i}" for i in range(1, len(opened) + 1)] or not 1 <= len(opened) <= 4:
        raise ValueError("开放产品必须为 t1—tN，N 为 1—4")
    texts = {pid: read_utf8(path) for pid, path in files.items()}
    for pid, text in texts.items():
        issues = hard_issues(text)
        if issues:
            raise ValueError(f"{pid}: {'; '.join(issues)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for pid in opened:
            archive.writestr(f"{pid}.txt", texts[pid].encode("utf-8"))
    return audit_zip(output, opened)
