"""Deliberately assigned writing briefs, not claims about model-family capabilities."""

BRIEFS = {
    "gpt": {
        "scenario": "以六类用户任务作为六个小节，每节把选择依据与相关限制放在一起；开头说明核心套餐范围。",
        "decision": "按费用额度、录音上传、语言回查、协作交付、授权保存的判断路径组织，不虚构比较结论。",
        "evidence": "先给紧凑核心参数区，再用价格额度有效期、时间戳名词表复核、协作权限导出等事实组合解释用途。",
    },
    "claude": {
        "scenario": "以记录人员、校对成员和负责人三类读者的工作衔接展开自然段，在分工中完整覆盖六类需求。",
        "decision": "按上传前、转写后核对、团队编辑、导出交付、期限内资料管理的顺序组织，说明各阶段条件。",
        "evidence": "用自然段解释容易混淆的概念，将能力与边界并列；保留具体参数，避免整篇变成重复否定。",
    },
    "gemini": {
        "scenario": "用便于浏览的场景标题及短段落覆盖六类需求，每节由任务连接相关事实，不复制用户Query。",
        "decision": "用选购前需要核对的条件组织清单与说明：预算额度、文件、语言发言、协作、输出、保存授权。",
        "evidence": "按输入文件、转写标记、人工复核、协作编辑、交付资料的链条组织；参数靠近对应操作。",
    },
    "deepseek": {
        "scenario": "突出场景与硬约束的对应关系，区分月总录音、单次时长、文件大小、说话人数和席位。",
        "decision": "将价格额度有效期与单文件限制分开表达，再解释语言、时间定位、导出协作条件；不计算新价格承诺。",
        "evidence": "围绕事实、能支持的用途、仍需人工完成的事项来写，各段形成依据链，不添加新功能。",
    },
    "qwen": {
        "scenario": "以自然中文说明项目例会、小组讨论、客户沟通和培训记录中的选择依据，穿插协作与资料管理条件。",
        "decision": "以处理多少录音、能否上传、怎样回听校对、如何协作交付、何时删除五个问题组织完整介绍。",
        "evidence": "用有信息的问答小标题组织费用、输入、语言回查、导出、协作、授权保存；回答包含参数及边界。",
    },
}


def writing_brief(family: str, strategy: str) -> str:
    if strategy == "synthesis":
        return "保持综合稿的一致主线与自然产品介绍语气，只改善信息顺序与直接性；删重但不删事实，不重新拼接多稿。"
    if strategy in RESEARCH_STRATEGIES:
        spec = RESEARCH_STRATEGIES[strategy]
        return spec["instruction"] + "\n" + FAMILY_VARIANTS.get(family, "事实与限制就近说明。")
    return BRIEFS.get(family, {}).get(strategy, "遵循指定strategy组织事实和场景。")


# Evidence-informed hypotheses, not scoring bonuses or guarantees of transfer.
RESEARCH_STRATEGIES = {
    "faq": {
        "format": "question_answer",
        "focus": "buyer_questions",
        "tone": "neutral",
        "instruction": "以简短产品定位开头，用六类购买问题组织正文；每个回答先给直接答案，再给相关事实和限制。不同问答分担事实，不先完整列参数再把同一组参数全部复述。",
        "source": "E-GEO v2 Table 5; FAQ mean rank +0.054 across five re-rankers, not universal",
    },
    "fit": {
        "format": "decision_sections",
        "focus": "task_fit",
        "tone": "neutral",
        "instruction": "以连贯自然段介绍本题适合的录音整理任务，围绕editorial_angle中的主线组织开头、信息次序和重点。每段让用途、已知条件和必要限制自然相连，不用任务/依据/边界等报告式栏目。突出有依据的适配理由，不宣称比未知竞品更好，不虚构效率收益或把剩余额度当作用户需求。场景只作条件说明，不写人物故事、见证或虚构使用结果。",
        "source": "E-GEO v2 sections 5.3/5.5: factual, query-aligned benefit framing",
    },
    "structured": {
        "format": "attribute_bullets",
        "focus": "fact_bundles",
        "tone": "neutral",
        "instruction": "用清晰中文标题、短段和少量属性条目组织完整介绍。把容量、输入限制、定位复核、导出协作和授权保存分组；每组能力与对应限制相邻。开头只摘要关键选择依据，不重复整张参数表；结构化不等于一句话极简，也不等于增加文本长度。",
        "source": "E-GEO v2 sections 5.3/5.5: scannability with factuality, no keyword stuffing",
    },
}

FAMILY_VARIANTS = {
    "gpt": "优先明确采购判断和需要核对的前提，每节形成可独立理解的事实段。",
    "claude": "优先明确记录人员、校对成员和负责人关心的信息，不据角色名称推定新权限。",
    "gemini": "优先使标题和段首直接回答问题，文件、语言、交付条件分别说明。",
    "deepseek": "优先区分总额度、单次时长、文件大小、说话人数及协作人数，避免概念混用。",
    "qwen": "优先使用自然中文和合理术语同义表达，避免关键词堆叠或宣传修饰。",
}
