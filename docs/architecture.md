# 设计与实现

## 核心模块

- `models.py`与`bundle_models.py`：输入、候选、事实审核及推荐的结构化协议。
- `intent_inference.py`：来源侧角色意图、需求家族及分区校验。
- `strategies.py`、`editorial.py`、`lean_fusion.py`：多策略候选与融合。
- `validation.py`：格式、事实证据及提交包检查。
- `crowded.py`：BM25、TF-IDF和RRF词法检索代理。
- `evaluation.py`、`bundle.py`：单产品及多产品的推荐评估。
- `scoring.py`：名次、实际推荐数量与理由占比联合计分。
- `routing.py`、`concurrency.py`及`services/llm.py`：协议路由、有界并发、预算与日志。

## 实验边界

写作目标、事实来源和评估查询应有明确的分工。对照实验固定背景和查询，改变目标正文；对缓存校验完整请求条件，避免跨条件复用。按意图家族留出可减少近义查询泄漏，但不保证模拟需求代表真实隐藏分布。

支持某个语种、格式或角色列表，不应自动扩展成排他性结论、具体权限或效果保证。事实与内容审核是本地校验，不是官方放行承诺。

## 研究参考

- [E-GEO](https://arxiv.org/html/2511.20867v2)：FAQ、用途和结构化表达作为待验证策略。
- [RAID](https://arxiv.org/html/2508.11158v3)：来源意图及4W角色反思。
- [AgenticGEO](https://arxiv.org/html/2603.20213v1)：借鉴策略多样性与有限反馈，未复现其训练系统。
- [CNGEO](https://github.com/litonglab/CNGEO)：中文场景与受控评估参考，不作为正式竞品池。
