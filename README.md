# FACTS-GEO

固定事实约束下的多Agent生成式引擎优化框架。围绕产品介绍的候选生成、事实与内容审核、检索、推荐排序、理由曝光和版本选择组织实验。

## 框架

```mermaid
flowchart LR
    A[产品事实与原文] --> B[来源意图与写作计划]
    B --> C[多模型候选与融合]
    C --> D[格式、事实与内容校验]
    D --> E[固定候选池检索]
    Q[模拟用户需求] --> E
    E --> F[模型生成有序推荐与理由]
    F --> G[曝光计分、验证和选版]
```

- GPT、Claude、DeepSeek等可配置模型路由；FAQ、任务适配与结构化写法可以融合。
- 事实直接输入；来源意图采用Who、What、Why、How角色需求结构，模拟Query用于评估。
- 将召回、推荐名次和理由占比分开记录，支持同一查询下本队多产品曝光求和。
- 有界并发、同模型限流、共享调用预算、完整缓存键和断点记录。
- 事实证据绑定到实际正文片段；内容审核与推荐效果分别处理。
- 离线演示采用模拟响应，不调用真实API，也不将演示分数宣称为实际优化收益。

## 安装

需要Python 3.11或更高版本。在仓库根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

macOS/Linux可使用`.venv/bin/python`替换上述Python路径。

## 完整离线演示

以下命令只验证流程和输出，不需要密钥：

```powershell
python -m geo.cli competition run --product examples/competition/product.json --pool examples/competition/pool.json --queries examples/competition/queries.json --config configs/competition.yaml --output runs/demo --demo
```

若已创建虚拟环境，请先激活它，或使用其Python可执行文件。输出目录应使用未占用的新路径。

查看三个系列与三种策略的调用计划：

```powershell
python -m geo.cli competition plan --config configs/competition_matrix.yaml
python -m geo.cli competition lean-plan --config configs/competition_lean.yaml
```

## 真实模型运行

按服务商实际能力修改配置中的`base_url`、模型ID、协议、预算和并发限制；模型名称是请求路由，不保证端点可用。

```powershell
python scripts/run_private_competition.py --config configs/competition.yaml --product examples/competition/product.json --queries examples/competition/queries.json --pool examples/competition/pool.json --output runs/live-example
```

脚本在环境变量缺失时隐藏输入API密钥。也可自行设置`GEO_LLM_API_KEY`。`.env.example`只说明变量名称，程序不会自动载入`.env`。真实运行有API成本，先检查预算计划并使用新目录。

## 计分

正式曝光算术位于`src/geo/competition/scoring.py`：

```text
曝光 = 100 × 实际推荐数N × 本篇reason非空白字数
     ÷ 全部推荐reason非空白总字数 ÷ 本篇名次
```

未被推荐的产品贡献为0；API故障和协议非法不能伪装成未入选的0分。`config.yaml`另保留早期本地代理评分；正式曝光实验使用`configs/competition*.yaml`及competition模块，不能混用两种分数。

## 测试

```powershell
python -m pytest
```

测试使用模拟响应和本地样例，不要求模型API密钥。

## 目录

| 路径 | 用途 |
|---|---|
| `src/geo/competition/` | 多模型生成、意图、审核、检索和曝光评估 |
| `src/geo/competition/prompts/` | 框架实际提示词 |
| `src/geo/services/` | 模型协议、预算、输入和缓存等服务 |
| `configs/` | 可修改的运行配置 |
| `examples/` | 演示产品、候选池和查询 |
| `data/` | 测试用公开练习样例 |
| `tests/` | 回归测试 |
| `scripts/` | 隐藏输入密钥的运行入口及历史实验工具 |
| `docs/` | 运行与设计说明 |

本仓库发布代码框架和必要练习样例。正式产品原始资料、提交文案、运行Trace、评估结果和writeup材料保留在原工作区，不纳入此仓库。

部分历史实验工具依赖当时的冻结缓存与原目录，保留用于阅读方法实现；通用复现优先使用上述CLI和示例。模拟查询、近似竞争池和本地审核不能替代官方隐藏测试或审核结果。
