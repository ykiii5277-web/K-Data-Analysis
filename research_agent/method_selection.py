"""Retrieve methods by the requested estimand, independently of the provider."""
from collections import Counter
from functools import lru_cache
import re
import unicodedata

from .catalog import METHODS


# Phrases describe what the user wants to measure. Competing estimands are
# deliberately distinct even when they accept exactly the same columns.
INTENTS = {
    "levene": ("波动大小", "波动程度是否", "离散程度是否", "方差是否相同", "波动是否一致"),
    "two_sample_ks": ("整体分布是否相同", "整个分布", "分布形状是否相同", "分布形状差异"),
    "partial_corr": ("净相关", "净关联", "剔除共同影响后的相关"),
    "quantile": ("条件中位数", "条件分位", "高分位", "低分位"),
    "fin_risk": ("尾部损失", "尾部风险", "预期损失", "在险价值"),
    "fin_portfolio": ("组合波动最小", "最小方差组合", "最低波动组合"),
    "latent_lca": ("潜在人群", "潜在群体", "潜在分群", "归属概率"),
    "latent_lpa": ("潜在人群", "潜在群体", "潜在分群", "归属概率"),
    "apriori": ("经常一起购买", "经常被同时选择", "共同购买", "同购组合"),
    "pca": ("压缩指标", "压缩维度", "尽量保留方差", "少量综合指标"),
    "efa": ("潜在维度", "潜在构念", "题项结构"),
    "mixed_lmm": ("随机截距", "班级嵌套", "组内依赖"),
    "mixed_glmm": ("随机截距", "班级嵌套", "组内依赖"),
}


def _chunks(text):
    return re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", unicodedata.normalize("NFKC", text).lower())


def _phrases(text):
    return {chunk[i:i + n] for chunk in _chunks(text) for n in range(4, min(len(chunk), 8) + 1)
            for i in range(len(chunk) - n + 1)}


@lru_cache(maxsize=1)
def _catalog_index():
    from .method_lessons import GUIDES
    documents = {}
    for key, method in METHODS.items():
        parts = [method.label, method.help]
        if key in GUIDES:
            # Reuse the method-specific interpretation. Scenario names and
            # example records have no bearing on a user's research question.
            parts.append(GUIDES[key][3])
        documents[key] = _phrases("。".join(parts))
    frequency = Counter(phrase for terms in documents.values() for phrase in terms)
    return {key: {phrase for phrase in terms if frequency[phrase] <= 2} for key, terms in documents.items()}


def catalog_candidates(question, field_names):
    """Keep distinctive catalog phrases. Shared boilerplate cannot win a match."""
    query = question
    for field in sorted(field_names, key=len, reverse=True):
        query = query.replace(field, " ")
    terms = _phrases(query)
    ranked = []
    for kind, indexed in _catalog_index().items():
        intent = next((term for term in INTENTS.get(kind, ()) if term in query), "")
        matches = terms & indexed
        match = max(matches, key=lambda word: (len(word), word), default="")
        if intent or len(match) >= 6:
            ranked.append((kind, intent or match, 20 + len(intent) if intent else len(match)))
    return sorted(ranked, key=lambda row: -row[2])
