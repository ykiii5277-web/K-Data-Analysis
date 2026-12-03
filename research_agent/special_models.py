"""Financial, Bayesian, latent class and clustered models."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, special, stats

from .suite import need


def confidence_table(names, fit, alpha):
    ci = np.asarray(fit.conf_int(alpha=alpha))
    return pd.DataFrame({"项": names, "估计": np.asarray(fit.params), "标准误": np.asarray(fit.bse),
                         "区间下限": ci[:,0], "区间上限": ci[:,1], "p": np.asarray(fit.pvalues)})


def finance(data, p, o, r):
    key = p.kind
    if p.time:
        need(data[p.time].is_unique, "交易日期或序号必须唯一。")
        data = data.sort_values(p.time, kind="stable")
    order = data[p.time].to_numpy() if p.time else np.arange(1,len(data)+1)
    if key == "fin_returns":
        price = data[p.variables]
        need(len(data) >= 2 and (price > 0).all(axis=None), "至少两期记录，且复权价格必须严格为正。")
        returns = np.log(price).diff() if o["return_type"] == "log" else price.pct_change(fill_method=None)
        r.tables["收益序列"] = returns.iloc[1:].assign(期间=order[1:]).reset_index(drop=True)
        r.metrics["有效收益期数"] = len(returns)-1
        r.notes.append("保留输入时间顺序。首期没有上一期价格，不能计算收益率。")
        return
    used = p.variables or [p.outcome,*p.predictors]
    need((data[used] > -1).all(axis=None), "请使用小数形式的单期收益率，且各期收益率须大于 −1。")
    if key == "fin_event":
        y, x = (data[name].to_numpy(float) for name in p.variables)
        pos = o["event_row"]-1
        begin, stop = pos-o["event_before"], pos+o["event_after"]+1
        start = begin-o["est_window"]
        need(start >= 0 and stop <= len(data), "数据需覆盖完整估计窗和事件窗，请核对事件行及窗口。")
        train = sm.add_constant(x[start:begin], has_constant="add")
        need(np.linalg.matrix_rank(train)==2, "估计窗市场收益没有变化。")
        fit = sm.OLS(y[start:begin],train).fit()
        event = sm.add_constant(x[begin:stop],has_constant="add")
        expected = event@fit.params
        ar = y[begin:stop]-expected
        # CAR variance includes estimation error of the same fitted coefficients.
        total = event.sum(axis=0)
        se = np.sqrt(len(ar)*fit.mse_resid+total@fit.cov_params()@total)
        need(se > 0, "估计窗残差没有变化，无法计算 CAR 区间。")
        critical = stats.t.isf(p.alpha/2,fit.df_resid)
        r.metrics.update({"CAR":ar.sum(),"区间下限":ar.sum()-critical*se,"区间上限":ar.sum()+critical*se,
                          "双侧 p":2*stats.t.sf(abs(ar.sum()/se),fit.df_resid),"市场 β":fit.params[1]})
        r.tables["事件期异常收益"] = pd.DataFrame({"相对事件日":np.arange(begin-pos,stop-pos),
            "期间":order[begin:stop],"实际":y[begin:stop],"预期":expected,"异常收益":ar,"累计异常收益":ar.cumsum()})
        r.notes.append("CAR 区间依赖估计与事件期残差独立、同方差的市场模型。")
        return
    if key == "fin_factor":
        design = sm.add_constant(data[p.predictors].to_numpy(float),has_constant="add")
        lags = o["hac_lags"]
        need(len(data)>design.shape[1]+max(3,lags) and np.linalg.matrix_rank(design)==design.shape[1], "时间期数不足或因子共线。")
        fit = sm.OLS(data[p.outcome].to_numpy(float),design).fit(cov_type="HAC",cov_kwds={"maxlags":lags})
        r.metrics["样本内 R²"] = fit.rsquared
        r.tables["因子暴露"] = confidence_table(["每期截距", *p.predictors],fit,p.alpha)
        r.notes.append("回归使用当前数据行序。若有时间字段，请在分析前按时间排好。截距和因子暴露不代表未来收益。")
        return
    if key == "fin_portfolio":
        returns = data[p.variables].to_numpy(float)
        need(len(returns)>len(p.variables) and np.any(np.std(returns,axis=0)>0), "用于估计协方差的有效期间须多于资产数。")
        cov = np.cov(returns,rowvar=False)*o["periods"]
        means = returns.mean(0)*o["periods"]
        size = len(means)
        penalty = o["aversion"] if o["objective"]=="mean_var" else 1.
        reward = means if o["objective"]=="mean_var" else np.zeros(size)
        fit = optimize.minimize(lambda w: penalty/2*(w@cov@w)-reward@w, np.full(size,1/size),
            jac=lambda w: penalty*(cov@w)-reward, bounds=[(0,1)]*size,
            constraints={"type":"eq","fun":lambda w: w.sum()-1}, method="SLSQP",options={"ftol":1e-11})
        need(fit.success and abs(fit.x.sum()-1)<1e-7, "组合优化未收敛，请检查协方差与参数。")
        w = fit.x
        r.tables["组合权重"] = pd.DataFrame({"资产":p.variables,"权重":w,"历史算术年化收益":means})
        r.metrics.update({"历史算术年化收益":w@means,"历史年化波动率":np.sqrt(max(0,w@cov@w))})
        r.notes.append("结果基于输入期内的样本均值与协方差，未计交易成本或进行样本外检验。")
        return
    y = data[p.outcome].to_numpy(float)
    need(len(y)>=5 and np.std(y)>0, "至少需要五条有变化的有效收益记录。")
    if key == "fin_risk":
        loss = -y
        level = o["confidence"]
        if o["risk_method"]=="gaussian":
            z=stats.norm.ppf(level)
            var=loss.mean()+loss.std(ddof=1)*z
            es=loss.mean()+loss.std(ddof=1)*stats.norm.pdf(z)/(1-level)
        else:
            worst = np.sort(loss)[::-1]
            count = len(loss)*(1-level)
            whole = int(np.floor(count))
            var = worst[max(0,int(np.ceil(count))-1)]
            es = (worst[:whole].sum() +(count-whole)*worst[min(whole,len(worst)-1)])/count
        r.metrics.update({"置信水平":level,"损失 VaR":var,"损失 ES":es,"样本期数":len(y)})
        r.tables["逐期损失"] = pd.DataFrame({"期间":order,"损失":loss,"达到或超过 VaR":loss>=var})
        if len(y)*(1-level)<10:
            r.warnings.append("经验尾部观测很少，估计对少量极端记录敏感。")
        return
    wealth = np.exp(np.log1p(y).cumsum())
    peak = np.maximum.accumulate(np.r_[1,wealth])[1:]
    dd = wealth/peak-1
    periods = o["periods"]
    r.metrics.update({"复合年化收益率":np.expm1(np.log1p(y).mean()*periods),
        "年化波动率":y.std(ddof=1)*np.sqrt(periods),
        "年化夏普":np.sqrt(periods)*(y.mean()-o["risk_free"])/y.std(ddof=1),"最大回撤":-dd.min()})
    if p.predictors:
        excess = y-data[p.predictors[0]].to_numpy(float)
        r.metrics.update({"算术年化超额":periods*excess.mean(),"年化跟踪误差":np.sqrt(periods)*excess.std(ddof=1)})
    r.tables["净值与回撤"] = pd.DataFrame({"期间":order,"净值":wealth,"回撤":dd})


def bayes(data, p, o, r):
    kind = p.kind
    alpha = p.alpha
    rng = np.random.default_rng(p.seed)

    def summarize(samples, comparison=0.):
        return {"后验均值":np.mean(samples),"区间下限":np.quantile(samples,alpha/2),
                "区间上限":np.quantile(samples,1-alpha/2),"高于参照的后验概率":np.mean(samples>comparison)}

    if kind in {"bayes_prop","bayes_mcnemar"}:
        if kind == "bayes_prop":
            y = data[p.outcome].to_numpy(float)
            need(np.isin(y,[0,1]).all(), "事件列必须是 0 或 1。")
            count, total, ref = int(y.sum()),len(y),o["p0"]
        else:
            a,b = (data[c].to_numpy(float) for c in p.variables)
            need(np.isin(a,[0,1]).all() and np.isin(b,[0,1]).all(), "两列均使用 0/1。")
            count, total, ref = int(((a==0)&(b==1)).sum()),int((a!=b).sum()),.5
            need(total>0, "没有分歧配对，方向后验没有数据支持。")
            r.metrics.update({"0→1 对数": count,"1→0 对数":total-count})
        posterior = stats.beta(o["prior_a"]+count,o["prior_b"]+total-count)
        r.metrics.update({"事件数":count,"分母":total,"参照":ref,"后验均值":posterior.mean(),
                           "区间下限":posterior.ppf(alpha/2),"区间上限":posterior.ppf(1-alpha/2),
                           "高于参照的后验概率":posterior.sf(ref)})
        x = np.linspace(.001,.999,201)
        r.tables["后验密度"] = pd.DataFrame({"参数":x,"密度":posterior.pdf(x)})
        return
    if kind == "bayes_table":
        tab = pd.crosstab(data[p.group],data[p.outcome])
        need(min(tab.shape)>=2 and tab.size<=400, "各方向至少两个类别，列联表最多 400 格。")
        counts = tab.to_numpy()
        draws = rng.dirichlet(counts.ravel()+o["prior_a"],size=o["draws"]).reshape((-1,*counts.shape))
        rows = draws.sum(axis=2,keepdims=True)
        cols = draws.sum(axis=1,keepdims=True)
        expected = rows*cols
        v = np.sqrt(((draws-expected)**2/expected).sum(axis=(1,2))/(min(counts.shape)-1))
        r.metrics.update(summarize(v))
        r.tables["观测计数"] = tab.reset_index()
        r.tables["组内后验比例"] = pd.DataFrame((draws/rows).mean(axis=0),index=tab.index,columns=tab.columns).reset_index()
        r.notes.append("关联强度是 Cramér V 的后验分布。连续先验下大于零的概率不是独立性的贝叶斯因子。")
        r.metrics.pop("高于参照的后验概率")
        return
    if kind == "bayes_corr":
        a,b = data[p.variables].to_numpy(float).T
        need(len(a)>3 and min(np.std(a),np.std(b))>0, "需要至少四对且两列都有变化。")
        corr = np.corrcoef(a,b)[0,1]
        need(abs(corr)<1-1e-12, "完美相关不适用本 Fisher z 近似。")
        variance = 1/(len(a)-3+1/o["prior_sd"]**2)
        posterior = stats.norm(np.arctanh(corr)*(len(a)-3)*variance,np.sqrt(variance))
        r.metrics.update({"样本 Pearson r":corr,"后验中位数":np.tanh(posterior.median()),
            "区间下限":np.tanh(posterior.ppf(alpha/2)),"区间上限":np.tanh(posterior.ppf(1-alpha/2)),
            "正相关后验概率":posterior.sf(0)})
        axis=np.linspace(-.995,.995,301)
        r.tables["后验密度"]=pd.DataFrame({"参数":axis,"密度":posterior.pdf(np.arctanh(axis))/(1-axis**2)})
        return
    if kind == "bayes_reg":
        y = data[p.outcome].to_numpy(float)
        x = data[p.predictors].to_numpy(float)
        sd = x.std(axis=0)
        need(len(y)>x.shape[1]+2 and (sd>0).all(), "数据量不足或解释变量恒定。")
        design = sm.add_constant((x-x.mean(axis=0))/sd,has_constant="add")
        precision = design.T@design+np.eye(design.shape[1])/o["prior_scale"]
        inverse = np.linalg.inv(precision)
        mean = inverse@(design.T@y)
        shape = 1+len(y)/2
        scale = 1+.5*(y-design@mean)@(y-design@mean)+.5*(mean@mean)/o["prior_scale"]
        se = np.sqrt(scale/shape*np.diag(inverse))
        ci = stats.t.isf(alpha/2,2*shape)*se
        r.tables["回归系数后验"] = pd.DataFrame({"项":["截距",*p.predictors],"后验均值":mean,"区间下限":mean-ci,
            "区间上限":mean+ci,"为正的后验概率":stats.t.cdf(mean/se,2*shape)})
        r.notes.append("解释变量先标准化，斜率对应解释变量增加一个样本标准差。先验为条件正态与 IG(1,1)。")
        return

    def draw_means(y):
        need(len(y)>=3 and np.std(y)>0, "每组或配对差至少有三个有效且有变化的值。")
        return y.mean()+stats.sem(y)*rng.standard_t(len(y)-1,size=o["draws"])

    if kind == "bayes_t":
        a = data[p.variables[0]].dropna().to_numpy(float)
        if len(p.variables)==1:
            draws = draw_means(a)
            label, ref = "单组均值", o["reference"]
        else:
            b = data[p.variables[1]].dropna().to_numpy(float)
            draws = draw_means(a-b) if o["comparison"]=="paired" else draw_means(a)-draw_means(b)
            label, ref = f"{p.variables[0]} − {p.variables[1]}", 0.
        r.metrics.update(summarize(draws,ref))
        r.metrics["参照"] = ref
        r.tables["比较"] = pd.DataFrame([{"方向":label, **r.metrics}])
    else:
        labels, draws = [], []
        groups = data.groupby(p.group,observed=True)
        need(2<=groups.ngroups<=20, "需要 2–20 个有效组。")
        for name, group in groups:
            labels.append(name)
            draws.append(draw_means(group[p.outcome].to_numpy(float)))
        best = np.argmax(draws,axis=0)
        r.tables["组均值后验"] = pd.DataFrame([{"组别":name, **summarize(draws[i]),"均值为最大概率":np.mean(best==i)}
            for i,name in enumerate(labels)])
        from itertools import combinations
        r.tables["两两差值后验"] = pd.DataFrame([{"比较":f"{labels[i]} − {labels[j]}",**summarize(draws[i]-draws[j])}
            for i,j in combinations(range(len(labels)),2)])
    r.notes.append("独立组或配对差使用正态采样与方差参考先验的 Student t 后验，概率由后验抽样估计。")


def categorical_mixture(items, classes, rng, repetitions):
    count = len(items[0])
    best = None
    encoded = [np.eye(item.max()+1)[item] for item in items]
    for _ in range(repetitions):
        membership = rng.dirichlet(np.full(classes,.35),count)
        for iteration in range(500):
            sizes = membership.sum(axis=0)
            proportions = (sizes + 1e-7)/(count+classes*1e-7)
            probabilities = []
            log_prob = np.broadcast_to(np.log(proportions),(count,classes)).copy()
            for indicators in encoded:
                component = membership.T@indicators + 1e-7
                component /= component.sum(axis=1,keepdims=True)
                probabilities.append(component)
                log_prob += indicators@np.log(component).T
            log_denominator = special.logsumexp(log_prob,axis=1,keepdims=True)
            tentative = np.exp(log_prob-log_denominator)
            converged = np.max(abs(tentative-membership)) < 1e-5
            membership = tentative
            if converged:
                break
        log_likelihood = float(log_denominator.sum())
        candidate = (log_likelihood,membership,probabilities,converged)
        if best is None or (converged,log_likelihood)>(best[3],best[0]):
            best = candidate
    parameters = classes-1+classes*sum(indicator.shape[1]-1 for indicator in encoded)
    ll,membership,probabilities,converged = best
    return -2*ll+np.log(count)*parameters,ll,membership,probabilities,converged


def latent(data, p, o, r):
    from sklearn.mixture import GaussianMixture
    from sklearn.preprocessing import StandardScaler

    need(30+o["max_classes"]*2<=len(data)<=20000, "完整样本不足以比较所选类别数，或超过 20,000 条上限。")
    frames, category_levels = [], []
    if p.kind == "latent_lpa":
        values = data[p.variables].to_numpy(float)
        need((values.std(axis=0)>0).all(), "指标不应为常数。")
        scale = StandardScaler().fit(values)
        standardized = scale.transform(values)
    else:
        items = []
        for column in p.variables:
            codes, levels = pd.factorize(data[column].astype(str),sort=True)
            need(2<=len(levels)<=10, f"「{column}」需有 2–10 个有效类别。")
            items.append(codes)
            category_levels.append(levels)
    rng = np.random.default_rng(p.seed)
    candidates = []
    for k in range(1,o["max_classes"]+1):
        if p.kind == "latent_lpa":
            model = GaussianMixture(n_components=k,covariance_type=o["covariance"],n_init=5,random_state=p.seed,max_iter=400).fit(standardized)
            record = (model.bic(standardized),model.score(standardized)*len(data),model.predict_proba(standardized),
                      scale.inverse_transform(model.means_),model.converged_)
        else:
            record = categorical_mixture(items,k,rng,o["initializations"])
        bic,ll,membership,details,converged = record
        frames.append({"类别数": k,"BIC":bic,"对数似然":ll,"收敛":converged})
        if converged:
            candidates.append((bic,k,membership,details))
    need(bool(candidates), "所有候选模型均未收敛。")
    bic,k,membership,details=min(candidates,key=lambda item:item[0])
    result_rows = pd.DataFrame({"原行索引":data.index, "最可能类别":membership.argmax(axis=1)+1})
    for i in range(k):
        result_rows[f"类别 {i+1} 后验概率"]=membership[:,i]
    r.metrics.update({"选中类别数":k,"BIC":bic,"平均最大归属概率":float(membership.max(axis=1).mean())})
    r.tables["类别数比较"] = pd.DataFrame(frames)
    r.tables["样本归属"] = result_rows
    if p.kind == "latent_lpa":
        r.tables["类别均值"] = pd.DataFrame(details, columns=p.variables).assign(类别=np.arange(1,k+1))
    else:
        r.tables["条件反应概率"] = pd.DataFrame([{"指标":name,"取值":level,"类别":idx+1,"概率":value}
            for name,levels,prob in zip(p.variables,category_levels,details)
            for idx,profile in enumerate(prob) for level,value in zip(levels,profile)])
    r.notes.append("按收敛模型的最小 BIC 选类。类别号无大小意义，低归属概率需要谨慎解释。")


def mixed(data, p, o, r):
    group = data[p.group].astype(str)
    counts = group.value_counts()
    need(len(counts)>=4 and counts.ge(2).sum()>=4, "至少四个各包含两条有效记录的群组。")
    names = ["截距",*p.predictors]
    raw = data[p.predictors].to_numpy(float)
    x = sm.add_constant(raw,has_constant="add")
    y = data[p.outcome].to_numpy(float)
    need(len(y)>x.shape[1]+len(counts) and np.linalg.matrix_rank(x)==x.shape[1], "有效观测量不足或固定效应共线。")
    if p.kind=="mixed_lmm":
        if o["random_slope"]:
            variances=data.groupby(p.group,observed=True)[p.predictors[0]].nunique()
            need(variances.ge(2).sum()>=4, "随机斜率需要多个群组具有组内变异。")
        re = x[:,:2] if o["random_slope"] else None
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always")
            fit=sm.MixedLM(y,x,groups=group,exog_re=re).fit(reml=o["reml"],method=["lbfgs","powell"],maxiter=500)
        need(fit.converged, "线性混合模型未收敛，请检查随机效应设置。")
        ci = np.asarray(fit.conf_int(alpha=p.alpha))[:len(names)]
        r.tables["固定效应"] = pd.DataFrame({"项":names,"估计":fit.fe_params,"标准误":fit.bse_fe,
            "区间下限":ci[:,0],"区间上限":ci[:,1],"p":np.asarray(fit.pvalues)[:len(names)]})
        re_names=names[:fit.cov_re.shape[0]]
        r.tables["随机效应协方差"] = pd.DataFrame(fit.cov_re,columns=re_names).assign(项=re_names)
        r.metrics["残差方差"]=fit.scale
        if not o["random_slope"]:
            r.metrics["ICC"]=fit.cov_re[0,0]/(fit.cov_re[0,0]+fit.scale)
        if recorded:
            r.warnings.append("优化器曾报告收敛或协方差边界提示，需同时核对方差成分。")
        return
    from scipy.sparse import csr_matrix
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM, PoissonBayesMixedGLM
    relative = raw.std(axis=0)
    z = sm.add_constant((raw-raw.mean(axis=0))/relative,has_constant="add")
    code, levels = pd.factorize(group)
    need(len(levels)<=500, "此版本最多拟合 500 个群组。")
    indicators=csr_matrix((np.ones(len(code)),(np.arange(len(code)),code)),shape=(len(code),len(levels)))
    model_class=BinomialBayesMixedGLM if o["glm_family"]=="binary" else PoissonBayesMixedGLM
    need((np.isin(y,[0,1]).all() and np.unique(y).size==2) if o["glm_family"]=="binary"
         else ((y>=0).all() and (y==np.floor(y)).all() and y.sum()>0), "二项需同时有 0 与 1，Poisson 需非负整数与非零事件。")
    prior_dimension=z.shape[1]+1+len(levels)
    fitted=model_class(y,z,indicators,np.zeros(len(levels),dtype=int),vcp_p=.5).fit_vb(
        mean=np.zeros(prior_dimension),sd=np.ones(prior_dimension))
    need(fitted.optim_retvals.success and np.isfinite(fitted.fe_mean).all(), "GLMM 变分迭代未收敛。")
    width=stats.norm.isf(p.alpha/2)*fitted.fe_sd
    r.tables["固定效应后验"] = pd.DataFrame({"项":names,"后验均值":fitted.fe_mean,"后验标准差":fitted.fe_sd,
        "区间下限":fitted.fe_mean-width,"区间上限":fitted.fe_mean+width,"效应比":np.exp(fitted.fe_mean)})
    r.tables["群组随机截距"] = pd.DataFrame({"群组": levels,"后验均值":fitted.vc_mean,"后验标准差":fitted.vc_sd})
    r.metrics["随机截距标准差（对数均值的指数）"]=float(np.exp(fitted.vcp_mean[0]))
    r.notes.append("连续预测项先标准化。后验区间为变分近似，需结合模型收敛和外部检验。")
