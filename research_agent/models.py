from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from .catalog import KEYS, LABELS
from .analysis_options import validate_options


class Proposal(BaseModel):
    """The only operation the model can request. No model-generated code runs."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["descriptive", "group_comparison", "correlation", "regression"]
    outcome: str
    group: str | None
    predictors: list[str]
    covariates: list[str]
    batch: str | None
    correlation_method: Literal["pearson", "spearman"]
    rationale: str
    questions: list[str]


AnalysisKind = Literal[*KEYS]


class AnalysisPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: AnalysisKind = "descriptive"
    outcome: str
    group: str | None = None
    predictors: list[str] = Field(default_factory=list)
    covariates: list[str] = Field(default_factory=list)
    batch: str | None = None
    subject: str | None = None
    design: Literal["unknown", "independent", "paired"] = "unknown"
    correlation_method: Literal["pearson", "spearman"] = "pearson"
    alpha: float = Field(default=0.05, ge=0.001, le=0.2)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    unit: str = "未提供"
    question: str = ""
    research_notes: str = ""
    duplicates_acknowledged: bool = False
    missing_policy: Literal["complete_case"] = "complete_case"
    variables: list[str] = Field(default_factory=list)
    test_value: float = 0.0
    n_components: int = Field(default=2, ge=1, le=20)
    positive_class: str | None = None
    scale_confirmed: bool = False
    categorical_covariates: list[str] = Field(default_factory=list)
    time: str | None = None
    event: str | None = None
    instruments: list[str] = Field(default_factory=list)
    cost_variables: list[str] = Field(default_factory=list)
    weights: list[float] = Field(default_factory=list)
    category_order: list[str] = Field(default_factory=list)
    primary_term: str | None = None
    validate_prediction: bool = False
    comparison_logistic_c: float | None = Field(default=None, gt=0)
    categorical_predictors: list[str] = Field(default_factory=list)
    ordered_features: list[str] = Field(default_factory=list)
    ordered_feature_labels: dict[str, dict[str, str]] = Field(default_factory=dict)
    validate_clusters: bool = False
    validate_forecast: bool = False
    task: Literal["classification", "regression"] = "classification"
    test_fraction: float = Field(default=.25, ge=.1, le=.5)
    horizon: int = Field(default=10, ge=1, le=100)
    lags: int = Field(default=2, ge=1, le=12)
    season: int = Field(default=12, ge=2, le=365)
    order: tuple[int, int, int] = (1, 0, 0)
    bootstrap_reps: int = Field(default=500, ge=200, le=3000)
    quantile: float = Field(default=.5, ge=.05, le=.95)
    penalty: float = Field(default=1., gt=0, le=100)
    min_support: float = Field(default=.1, ge=.01, le=.9)
    options: dict[str, str | bool | int | float | None] = Field(default_factory=dict)
    chart_color: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    chart_style: Literal["classic", "grid", "clean", "paper"] = "classic"
    detail_figures: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_options(self):
        validate_options(self.kind, self.task, self.options, len(self.predictors))
        return self


_OLD_LABELS = {
    "descriptive": "描述统计与分布",
    "group_comparison": "组间比较",
    "correlation": "相关分析",
    "regression": "线性回归",
    "frequency": "频数与百分比",
    "crosstab": "交叉表 / 卡方 / Fisher",
    "nonparametric": "Mann–Whitney / Kruskal–Wallis",
    "wilcoxon": "两条件配对 Wilcoxon",
    "friedman": "多条件重复测量 Friedman",
    "normality": "正态性与分布诊断",
    "reliability": "量表信度 Cronbach α",
    "pca": "主成分分析 PCA",
    "factor_analysis": "探索性因子分析 EFA",
    "logistic": "二元 Logistic 回归",
    "one_sample": "单样本 t 检验",
}
KIND_LABELS = LABELS
