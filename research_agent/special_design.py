"""Construction and diagnostics for structured experiment designs."""
from itertools import combinations, product
from math import comb, gcd, prod

import numpy as np
import pandas as pd
from scipy import linalg, stats

from .suite import need


def matrix_terms(x, names, power=2, *, mixture=False):
    columns = list(x.T)
    labels = list(names)
    if not mixture:
        columns.insert(0,np.ones(len(x)))
        labels.insert(0,"截距")
    if power == 2:
        if not mixture:
            columns.extend(x.T**2)
            labels.extend(f"{name}²" for name in names)
        for a,b in combinations(range(len(names)),2):
            columns.append(x[:,a]*x[:,b])
            labels.append(f"{names[a]} × {names[b]}")
    return np.column_stack(columns),labels


def design_summary(x, columns, quadratic):
    if quadratic:
        design,names=matrix_terms(x,columns)
    else:
        design,names=matrix_terms(x,columns,1)
    singular=np.linalg.svd(design,compute_uv=False)
    rank=np.linalg.matrix_rank(design)
    leverage=np.einsum("ij,ji->i",design,np.linalg.pinv(design))
    condition=singular[0]/singular[-1] if rank==design.shape[1] else None
    return {"运行数":len(x),"模型参数数":design.shape[1],"矩阵秩":rank,"条件数":condition,
            "残差自由度":len(x)-rank},leverage


def paley_conference(q):
    # For q = 1 mod 4 prime, the quadratic-character matrix is symmetric.
    residues={i*i%q for i in range(1,q)}
    matrix=np.ones((q+1,q+1))
    matrix[0,0]=0
    for i,j in product(range(q),repeat=2):
        difference=(i-j)%q
        matrix[i+1,j+1]=0 if difference==0 else 1 if difference in residues else -1
    return matrix


def simplex_grid(dimensions, degree):
    def parts(count,total):
        if count==1:
            yield (total,)
            return
        for head in range(total+1):
            for tail in parts(count-1,total-head):
                yield (head,*tail)
    return np.asarray(list(parts(dimensions,degree)),dtype=float)/degree


def orthogonal_array(shape,k):
    base, dimension = {"l4":(2,2),"l8":(2,3),"l9":(3,2),"l16":(2,4),"l27":(3,3)}[shape]
    storage=np.array(list(product(range(base),repeat=dimension)))
    representatives=[vec for vec in storage if vec.any() and vec[np.flatnonzero(vec)[0]]==1]
    need(k<=len(representatives), f"{shape.upper()} 最多提供 {len(representatives)} 个主效应列。")
    return (storage@np.asarray(representatives[:k]).T)%base+1


def generate_design(p,o,r):
    key=p.kind
    rng=np.random.default_rng(p.seed)
    k=o.get("factor_count",3)
    centers=o.get("centers",0)
    names=[f"因素 {i+1}" for i in range(k)]
    quadratic=False
    if key=="qc_doe":
        try:
            levels=[int(item.strip()) for item in o["levels"].split(",")] if o["levels"].strip() else [2]*k
        except ValueError as exc:
            raise ValueError("因素水平数须用逗号分隔的整数。") from exc
        need(len(levels)==k and all(2<=value<=8 for value in levels) and prod(levels)<=5000,
             "各因素须有 2–8 个水平，水平数个数须匹配因素数，且全因子组合最多 5000 个。")
        x=np.asarray(list(product(*(np.linspace(-1,1,n) for n in levels))))
    elif key=="qc_uniform":
        n=o["runs"]
        generators=[j for j in range(1,n) if gcd(j,n)==1]
        need(len(generators)>=k, "运行数与其互质的生成数太少，请增加运行数或减少因素数。")
        accepted=[1]
        for _ in range(k-1):
            remaining=[i for i in generators if i not in accepted]
            accepted.append(min(remaining,key=lambda i:stats.qmc.discrepancy(
                ((np.arange(n)[:,None]*np.array([*accepted,i]))%n+.5)/n,method="CD")))
        x=((np.arange(n)[:,None]*np.array(accepted))%n+.5)/n
        r.metrics["中心化 L2 偏差"]=stats.qmc.discrepancy(x,method="CD")
        r.tables["格点生成数"]=pd.DataFrame({"因素":names,"生成数":accepted})
    elif key=="qc_dsd":
        conference=paley_conference(5 if k<=6 else 13)[:,:k]
        x=np.vstack([conference,-conference,np.zeros((1,k))])
        pairs=list(combinations(range(k),2))
        second=np.column_stack([x**2,*(x[:,a]*x[:,b] for a,b in pairs)])
        centered=second-second.mean(axis=0)
        alias=np.max(np.abs(x.T@centered))
        r.metrics.update({"主效应与二阶项交叉积最大绝对值":alias,
                          "主效应列间最大绝对交叉积":np.abs((x.T@x)-np.diag(np.diag(x.T@x))).max()})
        r.notes.append("缩减因子数时保留会议矩阵的全部行。主效应与二阶项正交，全部二阶项仍可能无法同时估计。")
    elif key=="qc_doehlert":
        vertices=linalg.helmert(k+1,full=False).T/np.sqrt(2)
        x=np.vstack([*(vertices[i]-vertices[j] for i,j in product(range(k+1),repeat=2) if i!=j),
                     np.zeros((max(1,centers),k))])
        quadratic=True
    elif key=="qc_small_ccd":
        need(k<=8, "小复合设计最多 8 个因素。")
        corners=np.asarray(list(product((-1.,1.),repeat=k)))
        interactions=np.column_stack([np.ones(len(corners)),*(corners[:,i]*corners[:,j] for i,j in combinations(range(k),2))])
        _,_,pivots=linalg.qr(interactions.T,pivoting=True,mode="economic")
        corner_count=interactions.shape[1]
        axial=np.eye(k)*np.sqrt(k)
        x=np.vstack([corners[pivots[:corner_count]],axial,-axial,np.zeros((max(1,centers),k))])
        quadratic=True
        r.notes.append("用列主元 QR 选取足以独立估计交互项的角点。轴点采用 √k 的球面半径。")
    elif key=="qc_mix_design":
        degree=o["degree"]
        need(comb(k+degree-1,degree)<=5000, "混料格点最多 5000 个，请减少成分或阶数。")
        x=np.vstack([simplex_grid(k,degree),np.full((centers,k),1/k)])
        names=[f"成分 {i+1}" for i in range(k)]
        r.notes.append("各行成分份额和为 1。各成分的变化受到总量约束。")
    elif key=="qc_taguchi_design":
        x=orthogonal_array(o["array_family"],k)
        r.notes.append("各对主效应列的水平组合出现次数相同。使用前需核对所关心的交互混杂。")
    else:
        treatments=o["treatments"]
        if key=="qc_rcbd":
            blocks=[]
            for b in range(1,o["blocks"]+1):
                order=rng.permutation(treatments)+1 if o["shuffle"] else np.arange(1,treatments+1)
                blocks.extend((b,value) for value in order)
            result=pd.DataFrame(blocks,columns=["区组","处理"])
            r.metrics.update({"区组数":o["blocks"],"处理数":treatments})
        elif key=="qc_latin":
            order=rng.permutation(treatments) if o["shuffle"] else np.arange(treatments)
            row=rng.permutation(treatments) if o["shuffle"] else np.arange(treatments)
            col=rng.permutation(treatments) if o["shuffle"] else np.arange(treatments)
            result=pd.DataFrame([(i+1,j+1,order[(row[i]+col[j])%treatments]+1)
                                 for i,j in product(range(treatments),repeat=2)],columns=["行区组","列区组","处理"])
            r.metrics["方阵阶数"]=treatments
        else:
            size=o["block_size"]
            need(size<treatments and comb(treatments,size)<=2000, "块大小须小于处理数，完整组合构造最多 2000 个区组。")
            if (treatments,size)==(7,3):
                groups=[tuple(sorted((j+i)%7+1 for j in (0,1,3))) for i in range(7)]
                rep,pair=3,1
            else:
                groups=list(combinations(range(1,treatments+1),size))
                rep,pair=comb(treatments-1,size-1),comb(treatments-2,size-2)
            if o["shuffle"]:
                groups=[tuple(rng.permutation(groups[i])) for i in rng.permutation(len(groups))]
            result=pd.DataFrame([(i+1,value) for i,g in enumerate(groups) for value in g],columns=["区组","处理"])
            r.metrics.update({"区组数":len(groups),"处理重复次数 r":rep,"处理对共同出现数 λ":pair,"块内处理数 k":size})
            r.notes.append("7 个处理、3 个块内处理使用 Fano 平面。其他设置用全部 k 子集构造平衡区组。")
        r.tables["试验运行表"]=result.assign(运行号=np.arange(1,len(result)+1))
        r.metrics["运行数"]=len(result)
        return
    if o.get("shuffle"):
        x=x[rng.permutation(len(x))]
    result=pd.DataFrame(x,columns=names)
    result.insert(0,"运行号",np.arange(1,len(x)+1))
    r.tables["试验运行表"]=result
    r.metrics["运行数"]=len(x)
    if key in {"qc_doe","qc_dsd","qc_doehlert","qc_small_ccd","qc_taguchi_design"}:
        r.metrics.update(design_summary(x,names,quadratic)[0])
    if quadratic:
        need(r.metrics["矩阵秩"]==r.metrics["模型参数数"], "二阶设计矩阵未达到满秩。")


def coded_factors(data,columns):
    values=data[columns].to_numpy(float)
    lo,hi=values.min(axis=0),values.max(axis=0)
    need((hi>lo).all(), "因素中存在取值恒定的列。")
    middle=(hi+lo)/2
    half=(hi-lo)/2
    return (values-middle)/half,middle,half


def augment_design(data,p,o,r):
    names=p.variables
    x,center,scale=coded_factors(data,names)
    existing,_=matrix_terms(x,names)
    candidates=np.asarray(list(product((-1.,0.,1.),repeat=len(names))))
    seen={tuple(row) for row in x.round(10)}
    available=np.asarray([tuple(row) not in seen for row in candidates])
    need(available.sum()>=o["added_runs"], "现有设计外的候选点少于计划增补点数。")
    terms,_=matrix_terms(candidates,names)
    before=design_summary(x,names,True)[0]
    information=existing.T@existing+np.eye(existing.shape[1])*1e-7
    chosen=[]
    for _ in range(o["added_runs"]):
        inverse=np.linalg.inv(information)
        gain=np.einsum("ij,jk,ik->i",terms,inverse,terms)
        idx=int(np.where(available,gain,-np.inf).argmax())
        available[idx]=False
        chosen.append(idx)
        information+=np.outer(terms[idx],terms[idx])
    extra=candidates[chosen]
    r.tables["增补运行"]=pd.DataFrame(extra*scale+center,columns=names)
    r.tables["增补前后诊断"]=pd.DataFrame([{"阶段":"原设计",**before},
        {"阶段":"增补设计",**design_summary(np.vstack([x,extra]),names,True)[0]}])
    r.notes.append("在现有水平范围内，按 D 准则的行列式增益贪心增补。候选网格小时可能仍无法估计所有参数。")
