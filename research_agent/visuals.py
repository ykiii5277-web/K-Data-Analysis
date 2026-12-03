"""Plots for catalog methods; every plot has PNG, SVG and PDF exports."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from .suite import need, numeric
from .variable_info import calendar_order, is_calendar_label

def suite_charts(df,p,r,directory,formats):
    from .charts import chart_colormap
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    d = r.tables.get("绘图数据", r.plot_data.head(p.options.get("plot_rows", 5000)))
    k = p.kind
    paths = []
    fig, ax = plt.subplots(figsize=(7.5,5))
    color = p.chart_color or "#9b825c"

    def plot_groups():
        if not p.group:
            return [(None, np.ones(len(d), dtype=bool), color)]
        labels = d[p.group]
        counts = labels.value_counts(sort=False)
        counts = counts[counts.gt(0)]
        if is_calendar_label(p.group):
            counts = calendar_order(counts)
        colors = sns.color_palette("husl", len(counts))
        if p.chart_color and colors:
            colors[0] = color
        return [(str(value), labels.eq(value).to_numpy(dtype=bool), hue) for value, hue in zip(counts.index, colors)]

    def show_legend(groups):
        if p.group:
            ax.legend(title=p.group, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False,
                      ncols=1 if len(groups) <= 12 else 2)

    def save():
        fig.tight_layout()
        for ext in formats:
            path=directory/f"{k}.{ext}"; fig.savefig(path,dpi=300,bbox_inches="tight",facecolor="white"); paths.append(path)
        plt.close(fig)
    if k.startswith("viz_"):
        y=d.get(p.outcome)
        if k in {"viz_scatter","viz_quadrant","viz_bubble","viz_line","viz_roc"}:
            need(len(p.predictors)==1,"该图需要一个 X / 预测评分字段。")
            x=numeric(d,p.predictors).ravel()
            if k=="viz_roc":
                from sklearn.metrics import roc_curve,roc_auc_score
                actual=(y.astype(str)==p.positive_class).astype(int); fpr,tpr,_=roc_curve(actual,x)
                ax.plot(fpr,tpr,label=f"AUC={roc_auc_score(actual,x):.3f}"); ax.plot([0,1],[0,1],"--",color="gray"); ax.set(xlabel="假阳性率",ylabel="真阳性率"); ax.legend()
            else:
                numeric(d,[p.outcome])
                y_values = y.to_numpy()
                groups = plot_groups()
                if k == "viz_bubble":
                    size=numeric(d,p.variables).ravel()
                    sizes = 10 + size / size.max() * p.options.get("bubble_scale", 250)
                for label, observed, hue in groups:
                    xx, yy = x[observed], y_values[observed]
                    if k == "viz_line":
                        order = np.argsort(xx, kind="stable")
                        ax.plot(xx[order], yy[order], label=label, color=hue, linewidth=p.options.get("line_width", 1.5))
                    else:
                        points = sizes[observed] if k == "viz_bubble" else p.options.get("point_size", 20)
                        ax.scatter(xx, yy, label=label, alpha=.68 if p.group else .5, color=hue, s=points)
                if k == "viz_quadrant":
                    center = np.median if p.options.get("quadrant_center") == "median" else np.mean
                    ax.axhline(center(y_values), color="gray", linestyle="--")
                    ax.axvline(center(x), color="gray", linestyle="--")
                show_legend(groups)
                ax.set(xlabel=p.predictors[0],ylabel=p.outcome)
        elif k=="viz_wordcloud":
            from wordcloud import WordCloud
            from matplotlib import font_manager
            labels = y.dropna().astype(str).str.split().str.join(" ")
            counts = labels[labels.ne("")].value_counts().head(p.options.get("max_words", 200)).to_dict()
            need(bool(counts), "所选文本清理空白后没有可绘制的内容。")
            font=font_manager.findfont("Microsoft YaHei",fallback_to_default=True)
            word_style = {"color_func": lambda *args, **kwargs: color} if p.chart_color else {}
            cloud=WordCloud(font_path=font,width=1200,height=700,background_color="white",random_state=p.seed,
                            max_words=p.options.get("max_words", 200), **word_style).generate_from_frequencies(counts)
            ax.imshow(cloud,interpolation="bilinear"); ax.axis("off"); r.notes.append("词云按完整单元格文本计数，不自动中文分词。")
        elif k in {"viz_pie","viz_pareto"}:
            counts=y.astype(str).value_counts()
            if k=="viz_pie": ax.pie(counts,labels=counts.index,autopct="%1.1f%%", startangle=p.options.get("start_angle", 0))
            else:
                ax.bar(counts.index,counts,color=color); other=ax.twinx(); other.plot(np.arange(len(counts)),counts.cumsum()/counts.sum()*100,"o-",color="#556e79"); other.set_ylabel("累计百分比"); ax.tick_params(axis="x",rotation=45)
        elif k in {"viz_heatmap","viz_radar","viz_forest"}:
            need(len(p.variables)>=2,"至少选择两个数值指标。")
            a=numeric(d,p.variables)
            if k=="viz_heatmap": sns.heatmap(d[p.variables].corr(method=p.options.get("matrix_correlation", "pearson")),annot=True,fmt=".2f",center=0,cmap=chart_colormap(p, "BrBG", diverging=True),ax=ax)
            elif k=="viz_forest":
                means=a.mean(0); se=a.std(0,ddof=1)/np.sqrt(len(a)); margin=stats.t.ppf(1-p.alpha/2,len(a)-1)*se
                ax.errorbar(means,np.arange(len(means)),xerr=margin,fmt="o",color=color); ax.set_yticks(np.arange(len(means)),p.variables); ax.set_xlabel("原始均值及 t 置信区间（各指标量纲可能不同）")
            else:
                fig.clear(); ax=fig.add_subplot(111,projection="polar"); angles=np.linspace(0,2*np.pi,a.shape[1],endpoint=False); values=a.mean(0)
                ax.plot(np.r_[angles,angles[0]],np.r_[values,values[0]],color=color); ax.set_xticks(angles,p.variables); ax.set_title("原始均值雷达图：需先核实量纲")
        else:
            values=numeric(d,[p.outcome]).ravel()
            if k == "viz_hist":
                bins = np.histogram_bin_edges(values, bins=p.options.get("bins") or "auto")
                groups = plot_groups()
                for label, observed, hue in groups:
                    ax.hist(values[observed], bins=bins, density=p.options.get("density", False), label=label,
                            color=hue, edgecolor="white", alpha=.53 if p.group else 1.)
                show_legend(groups)
            elif k=="viz_kde": sns.kdeplot(x=values,fill=True,color=color,ax=ax,bw_adjust=p.options.get("bandwidth", 1.))
            elif k=="viz_qq":
                selection = p.options.get("qq_plot", "both")
                qq = pp = ax
                if selection == "both":
                    fig.clear()
                    qq, pp = fig.subplots(1, 2)
                if selection in {"both", "qq"}:
                    stats.probplot(values, dist="norm", plot=qq)
                    qq.lines[0].set_color(color)
                    qq.set_title("正态 Q-Q 图")
                if selection in {"both", "pp"}:
                    ordered = np.sort(values)
                    theoretical = stats.norm.cdf((ordered - values.mean()) / values.std(ddof=1))
                    empirical = (np.arange(len(values)) + .5) / len(values)
                    pp.scatter(theoretical, empirical, s=12, color=color)
                    pp.plot([0, 1], [0, 1], "--", color="gray")
                    pp.set(xlabel="理论累积概率", ylabel="经验累积概率", title="正态 P-P 图")
            elif k in {"viz_box","viz_violin","viz_error"}:
                groups=list(d.groupby(p.group,observed=True)) if p.group else [(p.outcome,d)]
                arrays=[g[p.outcome].to_numpy(float) for _,g in groups]; labels=[str(key) for key,_ in groups]
                if k=="viz_box": ax.boxplot(arrays,tick_labels=labels, whis=p.options.get("whisker", 1.5), showfliers=p.options.get("show_fliers", True), boxprops={"color": color})
                elif k == "viz_violin":
                    violin = ax.violinplot(arrays, showmedians=True,
                                           bw_method=lambda kde: kde.scotts_factor() * p.options.get("bandwidth", 1.))
                    for body in violin["bodies"]:
                        body.set_facecolor(color)
                    ax.set_xticks(range(1, len(labels) + 1), labels)
                else:
                    margin=[stats.t.ppf(1-p.alpha/2,len(a)-1)*stats.sem(a) for a in arrays]; ax.errorbar(range(len(arrays)),[a.mean() for a in arrays],yerr=margin,fmt="o",capsize=4,color=color); ax.set_xticks(range(len(labels)),labels)
            if k != "viz_qq":
                ax.set_ylabel("概率密度" if k == "viz_hist" and p.options.get("density") else p.outcome)
    elif "预测" in r.tables:
        table=r.tables["预测"]; ax.plot(table["未来步数"],table["预测"],color=color); ax.fill_between(table["未来步数"],table["区间下限"],table["区间上限"],alpha=.2,color=color)
    elif "KM生存函数" in r.tables:
        table=r.tables["KM生存函数"]; ax.step(np.r_[0,table["时间"]],np.r_[1,table["生存率"]],where="post",color=color); ax.set(xlabel="随访时间",ylabel="生存概率",ylim=(0,1.05))
    elif "一致性绘图数据" in r.tables:
        table=r.tables["一致性绘图数据"]; ax.scatter(table.iloc[:,0],table.iloc[:,1],s=20,alpha=.5,color=color)
        for v in r.metrics.values(): ax.axhline(v,color="gray",linestyle="--")
        ax.set(xlabel="两测量均值",ylabel="配对差")
    elif "评价得分" in r.tables:
        table=r.tables["评价得分"].head(30); ax.bar(np.arange(len(table)),table["得分"],color=color); ax.set(xlabel="对象序号（前30）",ylabel="评价得分")
    elif "特征重要性" in r.tables:
        table=r.tables["特征重要性"].sort_values("重要性").tail(20); ax.barh(table["特征"],table["重要性"],color=color)
    elif "自相关" in r.tables:
        table=r.tables["自相关"]; ax.bar(table["滞后"]-.18,table["ACF"],width=.36,label="ACF"); ax.bar(table["滞后"]+.18,table["PACF"],width=.36,label="PACF"); ax.legend()
    elif "指标权重" in r.tables or "权重" in r.tables:
        table=r.tables.get("指标权重",r.tables.get("权重")); ax.barh(table["指标"],table["权重"],color=color)
    elif "载荷矩阵" in r.tables: sns.heatmap(r.tables["载荷矩阵"].set_index("变量"),center=0,cmap="BrBG",ax=ax)
    elif p.group and p.group in d and p.outcome in d.select_dtypes(include="number") and not p.variables:
        groups = list(d.groupby(p.group, observed=True))
        ax.boxplot([group[p.outcome] for _, group in groups], tick_labels=[str(key) for key, _ in groups])
        ax.set(xlabel=p.group, ylabel=p.outcome)
    else:
        plt.close(fig)
        return paths
    if k!="viz_radar":ax.set_title(r.method)
    save(); return paths
