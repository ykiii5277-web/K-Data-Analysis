"""Synthetic datasets for source and frozen-executable acceptance checks."""
import numpy as np
import pandas as pd
from .catalog import METHODS
from .models import AnalysisPlan

def method_fixture(kind):
    from .special_catalog import SPECIAL
    if kind in SPECIAL:
        from .special_lessons import make_special_lesson
        lesson=make_special_lesson(kind)
        return lesson.frame,lesson.plan
    rng=np.random.default_rng(8); n=120
    x=rng.normal(size=(n,3)); y=1+.8*x[:,0]-.3*x[:,1]+rng.normal(0,.6,n)
    d=pd.DataFrame({"x":x[:,0],"z":x[:,1],"w":x[:,2],"y":y,"g":np.tile(["A","B"],60),
        "batch":np.tile(["C","C","D","D"],30),"third":np.tile(["E"]*4+["F"]*4,15),
        "binary":rng.binomial(1,.5,n),"b1":rng.binomial(1,.6,n),"b2":rng.binomial(1,.4,n),
        "count":rng.poisson(np.exp(.5+.3*x[:,0])),"ordinal":pd.cut(y,[-np.inf,.5,1.5,np.inf],labels=["低","中","高"]).astype(str),
        "nps":rng.integers(0,11,n),"time":np.arange(n),"followup":rng.uniform(1,50,n),"event":rng.binomial(1,.7,n),
        "id":[f"S{i}" for i in range(n)],"p1":np.exp(x[:,0]),"p2":np.exp(x[:,1]),"p3":np.exp(x[:,2])})
    p=dict(kind=kind,outcome="y",design="independent",duplicates_acknowledged=True,subject="id")
    roles=METHODS[kind].roles
    if "variables" in roles:p["variables"]=["x","z","w"]
    if "predictors" in roles:p["predictors"]=["x"]
    if "covariates" in roles:p["covariates"]=["z"]
    if "group" in roles:p["group"]="g"
    if "batch" in roles:p["batch"]="batch"
    if "time" in roles:p["time"]="time"
    if "scale" in roles:p["scale_confirmed"]=True
    if kind in {"frequency","crosstab","medical_chi","fisher","odds_ratio","kappa","mcnemar","correspondence","viz_pie","viz_pareto"}:p["outcome"]="binary"
    if kind in {"frequency"}:p["variables"]=["g","binary"]
    if kind in {"mcnemar","kappa"}:p["group"]="b1"
    if kind in {"logistic","probit","viz_roc"} or kind.startswith("ml_"):p["outcome"]="binary";p["positive_class"]="1"
    if kind=="viz_bubble":p["variables"]=["p1"]
    if kind=="viz_wordcloud":p["outcome"]="g"
    if kind in {"multiple_response","cochran_q","apriori"}:p["variables"]=["binary","b1","b2"]
    if kind=="nps":p["outcome"]="nps"
    if kind=="rwg":p["variables"]=["binary","b1","b2"];d[p["variables"]]+=1;p["test_value"]=2
    if kind in {"poisson","negative_binomial"}:p["outcome"]="count"
    if kind=="negative_binomial":d["count"]=rng.negative_binomial(2,.45,n)
    if kind in {"multinomial","ordinal"}:p["outcome"]="ordinal";p["category_order"]=["低","中","高"]
    if kind in {"two_way_anova","three_way_anova"}:p["covariates"]=[] if kind=="two_way_anova" else ["third"]
    if kind=="ancova":p["batch"]=None
    if kind=="iv2sls":p["instruments"]=["z","w"]
    if kind in {"kaplan_meier","cox"}:p["time"]="followup";p["event"]="event"
    if kind in {"wilcoxon","friedman","paired_t","repeated_anova"}:
        count=2 if kind in {"wilcoxon","paired_t"} else 3
        d=pd.DataFrame({"id":np.repeat(np.arange(40),count),"g":np.tile(list("ABC")[:count],40),"y":rng.normal(size=40*count)})
        p.update(design="paired",subject="id",group="g")
    if METHODS[kind].category=="综合评价":p["variables"]=["p1","p2","p3"]
    if kind=="coordination":p["variables"]=["p1","p2"]
    if kind=="ahp":
        w=np.array([1.,2.,3.]);d=pd.DataFrame(w[:,None]/w[None,:],columns=["p1","p2","p3"]);p.update(outcome="p1",subject=None)
    if kind in {"gini","theil"}:p["outcome"]="p1"
    return d,AnalysisPlan(**p)
