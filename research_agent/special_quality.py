"""Process measurements, equivalence and fitted experiment models."""
import ast
import operator
from itertools import combinations, product

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import optimize, stats
from statsmodels.stats.anova import anova_lm

from .special_design import coded_factors, design_summary, matrix_terms
from .special_models import confidence_table
from .suite import need


D2 = (1.128,1.693,2.059,2.326,2.534,2.704,2.847,2.970,3.078,3.173,3.258,3.336,
      3.407,3.472,3.532,3.588,3.640,3.689,3.735,3.778,3.819,3.858,3.895,3.931)
D4 = (3.267,2.574,2.282,2.114,2.004,1.924,1.864,1.816,1.777,1.744,1.717,1.693,
      1.672,1.653,1.637,1.622,1.608,1.597,1.585,1.575,1.566,1.557,1.548,1.541)


def process(data,p,o,r):
    key=p.kind
    y=data[p.outcome].to_numpy(float)
    n=len(y)
    need(n>=5, "至少五个有效测量值。")
    if key=="qc_plot":
        sorted_y=np.sort(y)
        r.tables["累积分布"] = pd.DataFrame({"测量值":sorted_y,"累计比例":np.arange(1,n+1)/n})
        r.metrics.update({"均值":y.mean(),"中位数":np.median(y),"标准差":y.std(ddof=1),
                          "第一四分位数":np.quantile(y,.25),"第三四分位数":np.quantile(y,.75)})
        return
    if p.time:
        need(data[p.time].is_unique, "测量时间或序号须唯一。")
        y=data.sort_values(p.time,kind="stable")[p.outcome].to_numpy(float)
    size=o["subgroup"]
    if size==1:
        centers=y
        ranges=np.r_[np.nan,np.abs(np.diff(y))]
        range_center=np.nanmean(ranges)
        within=range_center/D2[0]
        upper_r=D4[0]*range_center
        lower_r=0.
    else:
        need(n%size==0 and n//size>=3, "连续观测须能分为至少三个等大小子组，末组不可缺行。")
        groups=y.reshape(-1,size)
        centers=groups.mean(axis=1)
        ranges=np.ptp(groups,axis=1)
        range_center=ranges.mean()
        within=range_center/D2[size-2]
        upper_r=D4[size-2]*range_center
        lower_r=max(0.,2-D4[size-2])*range_center
    mean=float(y.mean())
    need(within>0 and y.std(ddof=1)>0, "组内变异估计为零，无法建立控制限或能力指数。")
    if key=="qc_control":
        half=3*within/np.sqrt(size)
        center_out=(centers<mean-half)|(centers>mean+half)
        range_out=(ranges<lower_r)|(ranges>upper_r)
        r.tables["控制限与观测"] = pd.DataFrame({"序号":np.arange(1,len(centers)+1),"测量统计量":centers,
            "中心线":mean,"上限":mean+half,"下限":mean-half,"极差":ranges,
            "极差中心":range_center,"极差上限":upper_r,"极差下限":lower_r,
            "测量越界":center_out,"极差越界":range_out})
        r.metrics.update({"测量越界数":int(center_out.sum()),"极差越界数":int(range_out.sum()),"组内标准差估计":within})
        return
    lower,upper=o["lower"],o["upper"]
    need(upper>lower, "规格上限必须高于下限。")
    overall=y.std(ddof=1)
    r.metrics.update({"Cp":(upper-lower)/(6*within),"Cpk":min(upper-mean,mean-lower)/(3*within),
        "Pp":(upper-lower)/(6*overall),"Ppk":min(upper-mean,mean-lower)/(3*overall),
        "超出规格比例":np.mean((y<lower)|(y>upper)),"组内标准差估计":within,"总体标准差":overall})
    r.tables["过程规格"] = pd.DataFrame([{"规格下限":lower,"中心":mean,"规格上限":upper}])
    r.notes.append("能力指标依赖稳定与近似正态过程。规格限是工程要求，控制限由过程数据估计。")


def equivalence(data,p,o,r):
    a,b = (data[name].dropna().to_numpy(float) for name in p.variables)
    lower,upper=o["lower"],o["upper"]
    need(upper>lower and len(a)>=3 and len(b)>=3, "等价界值须有序，且两列各至少有三个有效观测。")
    estimate=a.mean()-b.mean()
    if o["paired"]:
        diff=a-b
        se,df=stats.sem(diff),len(diff)-1
    else:
        va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b)
        se=np.sqrt(va+vb)
        need(se>0, "两组标准误为零。")
        df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
    need(se>0, "差值标准误为零。")
    p1=stats.t.sf((estimate-lower)/se,df)
    p2=stats.t.cdf((estimate-upper)/se,df)
    delta=stats.t.isf(p.alpha,df)*se
    r.metrics.update({"均值差":estimate,"区间下限":estimate-delta,"区间上限":estimate+delta,
                      "下界单侧 p":p1,"上界单侧 p":p2,"TOST p":max(p1,p2)})
    r.tables["等价判定"] = pd.DataFrame([{"方向":f"{p.variables[0]} − {p.variables[1]}",
        "等价下限":lower,"等价上限":upper,"区间水平":1-2*p.alpha,"达到等价证据":max(p1,p2)<p.alpha}])


def gauges(data,p,o,r):
    pivot=data.groupby([p.group,p.batch],observed=True)[p.outcome].agg(["mean","var","size"])
    parts=data[p.group].nunique()
    appraisers=data[p.batch].nunique()
    repeats=int(pivot["size"].iloc[0])
    need(parts>=3 and appraisers>=2 and repeats>=2 and len(pivot)==parts*appraisers
         and pivot["size"].eq(repeats).all(),"交叉 R&R 要求所有零件与评测者的组合都存在且重复次数相同。")
    means=pivot["mean"].unstack().to_numpy()
    overall=means.mean()
    pm,am=means.mean(axis=1),means.mean(axis=0)
    ss_p=appraisers*repeats*np.sum((pm-overall)**2)
    ss_a=parts*repeats*np.sum((am-overall)**2)
    ss_i=repeats*np.sum((means-pm[:,None]-am[None,:]+overall)**2)
    ss_e=float(((repeats-1)*pivot["var"]).sum())
    dfs=np.array([parts-1,appraisers-1,(parts-1)*(appraisers-1),parts*appraisers*(repeats-1)])
    ss=np.array([ss_p,ss_a,ss_i,ss_e])
    ms=ss/dfs
    vp=max(0.,(ms[0]-ms[2])/(appraisers*repeats))
    va=max(0.,(ms[1]-ms[2])/(parts*repeats))
    vi=max(0.,(ms[2]-ms[3])/repeats)
    ve=ms[3]
    grr=va+vi+ve
    total=vp+grr
    need(total>0, "数据没有变异。")
    comp=np.array([ve,va,vi,grr,vp,total])
    output=pd.DataFrame({"成分":["重复性","评测者","零件 × 评测者","总量具 R&R","零件间","总体"],
                         "方差成分":comp,"占总体方差":comp/total,"占总体研究变异":np.sqrt(comp/total)})
    if o["spec_width"]:
        output["占公差"]=6*np.sqrt(comp)/o["spec_width"]
    r.tables["方差分解"]=pd.DataFrame({"来源":["零件","评测者","交互","误差"],"自由度":dfs,"平方和":ss,"均方":ms})
    r.tables["量具 R&R"]=output
    r.metrics["可区分等级 ndc"]=max(1,int(np.floor(1.41*np.sqrt(vp/grr)))) if grr>0 else None
    r.notes.append("按平衡交叉随机效应 ANOVA 估计方差分量，负估计截为零。")


OPERATORS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:operator.pow}
FUNCTIONS={name:getattr(np,name) for name in ("exp","log","sqrt","sin","cos","tanh")}


def formula_function(formula):
    try:
        tree=ast.parse(formula.strip().replace("^","**"),mode="eval").body
    except SyntaxError as exc:
        raise ValueError("公式格式有误，请使用 a*exp(-b*x)+c 这样的右侧表达式。") from exc
    nodes=list(ast.walk(tree))
    need(len(nodes)<=80,"公式过长。")
    parameters=sorted({node.id for node in nodes if isinstance(node,ast.Name) and node.id in "abcd"})

    def compile_node(node):
        if isinstance(node,ast.Name) and node.id in {"x",*parameters}:
            return lambda values: values[node.id]
        if isinstance(node,ast.Constant) and type(node.value) in (int,float) and abs(node.value)<=1e9:
            return lambda values: float(node.value)
        if isinstance(node,ast.UnaryOp) and type(node.op) in {ast.UAdd,ast.USub}:
            arg=compile_node(node.operand)
            sign=-1 if isinstance(node.op,ast.USub) else 1
            return lambda values: sign*arg(values)
        if isinstance(node,ast.BinOp) and type(node.op) in OPERATORS:
            left,right=compile_node(node.left),compile_node(node.right)
            return lambda values: OPERATORS[type(node.op)](left(values),right(values))
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCTIONS and len(node.args)==1 and not node.keywords:
            arg=compile_node(node.args[0])
            return lambda values: FUNCTIONS[node.func.id](arg(values))
        raise ValueError("公式仅允许 x、参数 a–d、数值、基本运算及 exp/log/sqrt/sin/cos/tanh。")

    need(parameters and any(isinstance(node,ast.Name) and node.id=="x" for node in nodes),
         "公式必须含 x 和至少一个待估参数 a–d。")
    compiled=compile_node(tree)

    def curve(x,*args):
        with np.errstate(over="ignore",divide="ignore",invalid="ignore"):
            values=np.broadcast_to(compiled(dict(zip(["x",*parameters],[x,*args]))),x.shape)
        return np.clip(np.nan_to_num(values,nan=1e10,posinf=1e10,neginf=-1e10),-1e10,1e10)

    return curve,parameters


def nonlinear(data,p,o,r):
    curve,parameters=formula_function(o["formula"])
    try:
        initial=[float(value) for value in o["initial"].split(",")]
    except ValueError as exc:
        raise ValueError("初始参数须为逗号分隔的数值。") from exc
    need(len(initial)==len(parameters) and np.isfinite(initial).all(),"初始参数数目须与公式参数数相同。")
    y=data[p.outcome].to_numpy(float)
    x=data[p.predictors[0]].to_numpy(float)
    need(len(y)>len(initial)+2 and np.ptp(x)>0,"数据点过少或横轴没有变化。")
    try:
        coefficients,cov=optimize.curve_fit(curve,x,y,p0=initial,method="trf",max_nfev=3500)
    except (ValueError,RuntimeError) as exc:
        raise ValueError("非线性拟合未完成，请核对公式、数据范围与初始值。") from exc
    fitted=curve(x,*coefficients)
    need(np.isfinite(cov).all() and np.linalg.matrix_rank(cov)==len(initial) and np.abs(fitted).max()<1e10,
         "参数不可辨识或公式在输入范围内无效。")
    errors=np.sqrt(np.diag(cov))
    q=stats.t.isf(p.alpha/2,len(y)-len(initial))
    r.tables["参数估计"] = pd.DataFrame({"参数":parameters,"估计":coefficients,"标准误":errors,
        "区间下限":coefficients-q*errors,"区间上限":coefficients+q*errors})
    r.tables["拟合记录"] = pd.DataFrame({"横轴":x,"观测":y,"拟合":fitted,"残差":y-fitted}).sort_values("横轴")
    r.metrics["样本内 RMSE"]=np.sqrt(np.mean((y-fitted)**2))


def ols_fit(x,y):
    need(len(x)>x.shape[1] and np.linalg.matrix_rank(x)==x.shape[1],
         "设计矩阵未满秩或残差自由度不足，无法得到可解释的拟合。")
    return sm.OLS(y,x).fit()


def fitted_design(data,p,o,r):
    key=p.kind
    if key=="qc_diagnose":
        x,_,_=coded_factors(data,p.variables)
        r.metrics, leverage=design_summary(x,p.variables,o["quadratic"])
        model,names=matrix_terms(x,p.variables,2 if o["quadratic"] else 1)
        effects=model[:,1:]
        corr=pd.DataFrame(effects,columns=names[1:]).corr()
        r.tables["因素与项相关"] = corr.reset_index(names="模型项")
        r.tables["行杠杆"] = pd.DataFrame({"原行索引":data.index,"杠杆":leverage})
        vifs=[]
        for i,name in enumerate(names[1:]):
            y=effects[:,i]
            if np.ptp(y)==0:
                vifs.append(np.inf)
                continue
            design=np.delete(model,i+1,axis=1)
            resid=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
            error=float(resid@resid)
            total=float((y-y.mean())@(y-y.mean()))
            vifs.append(total/error if error>total*1e-12 else np.inf)
        r.tables["方差膨胀因子"]=pd.DataFrame({"模型项":names[1:],"VIF":vifs})
        if r.metrics["矩阵秩"]<r.metrics["模型参数数"]:
            r.warnings.append("设计中有混杂项，不能同时估计所列全部效应。")
        return
    if key=="qc_mix_fit":
        values=data[p.predictors].to_numpy(float)
        need((values>=0).all() and np.allclose(values.sum(axis=1),1,atol=1e-5),"混料比例必须非负且各行和为 1。")
        design,names=matrix_terms(values,p.predictors,2 if o["quadratic"] else 1,mixture=True)
        fit=ols_fit(design,data[p.outcome])
        r.tables["模型系数"]=confidence_table(names,fit,p.alpha)
        r.tables["拟合记录"]=pd.DataFrame({"观测":data[p.outcome],"拟合":fit.fittedvalues,"残差":fit.resid})
        r.notes.append("Scheffé 模型不单设截距。一次系数对应纯成分端点，交互表示偏离线性混合的程度。")
        return
    x,center,scale=coded_factors(data,p.predictors)
    if key=="qc_screen":
        design,names=matrix_terms(x,p.predictors,1)
        fit=ols_fit(design,data[p.outcome]).get_robustcov_results(cov_type="HC3")
        coef=confidence_table(names,fit,p.alpha)
        coef["低到高效应（编码 −1 到 +1）"]=2*coef["估计"]
        r.tables["筛选效应"]=coef.iloc[1:].sort_values("p")
        r.tables["因素相关"]=pd.DataFrame(x,columns=p.predictors).corr().reset_index(names="因素")
        r.notes.append("效应代表编码低点到高点的模型预测差。筛选结果可用于规划后续试验。")
        return
    design,names=matrix_terms(x,p.predictors)
    names=pd.Index(names)
    ys=p.variables if key=="qc_multi" else [p.outcome]
    fits=[ols_fit(design,data[y].to_numpy(float)) for y in ys]
    grid=np.asarray(list(product(np.linspace(-1,1,9),repeat=x.shape[1])))
    candidate_terms,_=matrix_terms(grid,p.predictors)
    predictions=np.column_stack([candidate_terms@fit.params for fit in fits])
    if key=="qc_multi":
        goals=[goal.strip() for goal in o["goals"].split(",")]
        try:
            weights=np.asarray([float(w) for w in o["weights"].split(",")]) if o["weights"].strip() else np.ones(len(ys))
            targets=[goal if goal in {"max","min"} else float(goal) for goal in goals]
        except ValueError as exc:
            raise ValueError("响应目标填 max、min 或数值，权重填正数。") from exc
        need(len(targets)==len(ys) and len(weights)==len(ys) and np.isfinite(weights).all() and (weights>0).all(),
             "响应、目标和正权重的个数须一致。")
        desirable=[]
        for i,target in enumerate(targets):
            lo,hi=data[ys[i]].min(),data[ys[i]].max()
            need(hi>lo,"响应中存在常量。")
            value=predictions[:,i]
            if target=="max":
                d=(value-lo)/(hi-lo)
            elif target=="min":
                d=(hi-value)/(hi-lo)
            else:
                need(lo<target<hi,"数值目标须位于该响应的观测范围内。")
                d=np.minimum((value-lo)/(target-lo),(hi-value)/(hi-target))
            desirable.append(np.clip(d,0,1))
        score=np.prod(np.asarray(desirable)**(weights/weights.sum())[:,None],axis=0)
        score_name="综合期望度"
        r.notes.append("各响应按观测范围转换为 0–1 期望度，并按权重取几何平均。")
    else:
        score=predictions[:,0]
        score_name="预测响应"
        r.notes.append("在各因素的观测范围内做网格搜索，以拟合响应最大为目标。网格优选条件应通过确认试验验证。")
    winners=np.argsort(-score,kind="stable")[:10]
    optimum=pd.DataFrame(grid[winners]*scale+center,columns=p.predictors)
    for i,name in enumerate(ys):
        optimum[f"预测 · {name}"]=predictions[winners,i]
    optimum[score_name]=score[winners]
    r.tables["候选条件"]=optimum
    for i,name in enumerate(ys):
        r.tables[f"系数 · {name}"]=confidence_table(names,fits[i],p.alpha)
    r.metrics[score_name]=score[winners[0]]


def factorial(data,p,o,r):
    key=p.kind
    names=p.variables if key!="qc_block_anova" else [p.group,p.batch]
    if key=="qc_block_anova":
        allocation=pd.crosstab(data[p.batch],data[p.group])
        need(min(allocation.shape)>=2 and allocation.eq(1).all(axis=None),"完整随机区组要求各区组每种处理恰有一个观测。")
    if key=="qc_taguchi_fit":
        combinations_table=[]
        for levels,group in data.groupby(names,observed=True):
            points=group[p.outcome].to_numpy(float)
            if o["sn_kind"]=="nominal":
                need(len(points)>=2 and points.std(ddof=1)>0 and points.mean()!=0,"望目型每个组合需重复观察，均值和标准差须非零。")
                sn=10*np.log10(points.mean()**2/points.var(ddof=1))
            else:
                need((points>0).all(),"望大或望小型信噪比要求响应严格为正。")
                term=points**2 if o["sn_kind"]=="smaller" else points**-2
                sn=-10*np.log10(term.mean())
            combinations_table.append(dict(zip(names,levels))|{"重复数":len(points),"响应均值":points.mean(),"信噪比":sn})
        table=pd.DataFrame(combinations_table)
        levels=[]
        for name in names:
            effect=table.groupby(name,observed=True)["信噪比"].mean()
            for level,sn in effect.items():
                levels.append({"因素":name,"水平":level,"平均信噪比":sn,"因素极差":effect.max()-effect.min()})
        r.tables["组合信噪比"]=table
        r.tables["水平效应"]=pd.DataFrame(levels).sort_values(["因素极差","平均信噪比"],ascending=False)
        r.notes.append("水平效应按试验组合等权平均。若设计不正交，均值差可能包含其他因素的影响。")
        return
    labels=[f"x{i+1}" for i in range(len(names))]
    frame=pd.DataFrame({label:data[name].astype(str).to_numpy() for label,name in zip(labels,names)})
    frame["y"]=data[p.outcome].to_numpy(float)
    need(all(2<=frame[label].nunique()<=12 for label in labels),"每个因素须有 2–12 个有效水平。")
    terms=[f"C({label})" for label in labels]
    rhs = "("+" + ".join(terms)+") ** 2" if o.get("interactions") else " + ".join(terms)
    model=smf.ols(f"y ~ {rhs}",data=frame)
    need(model.exog.shape[1]<len(frame) and np.linalg.matrix_rank(model.exog)==model.exog.shape[1],
         "因素组合未覆盖，或设计无法同时估计指定交互。")
    fit=model.fit()
    def rename(value):
        import re
        return re.sub(r"C\((x\d+)\)",lambda match: names[labels.index(match[1])],str(value))
    table=anova_lm(fit,typ=2).reset_index(names="来源")
    table["来源"]=table["来源"].map(rename)
    r.tables["II 型方差分析"]=table.rename(columns={"sum_sq":"平方和","df":"自由度","PR(>F)":"p"})
    r.tables["模型系数"]=confidence_table([rename(term) for term in fit.params.index],fit,p.alpha)
    r.metrics["R²"]=fit.rsquared


def mood(data,p,o,r):
    groups=list(data.groupby(p.group,observed=True))
    need(2<=len(groups)<=30 and all(len(group)>=3 for _,group in groups),"需要 2–30 组，每组至少三条。")
    test=stats.median_test(*(group[p.outcome].to_numpy(float) for _,group in groups),ties="below",correction=False)
    r.metrics.update({"合并中位数":test.median,"χ²":test.statistic,"p":test.pvalue})
    r.tables["组别计数"]=pd.DataFrame({"组别":[name for name,_ in groups],"高于中位数":test.table[0],"不高于中位数":test.table[1]})
    r.notes.append("并列等于合并中位数的观测计入较低一侧。")
