"""Training presentation and performance plotting helpers for Tutorial 1."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator
from ..core import export, verify_inputs

METHODS = ("CoProjNet", "XGBoost")
METHOD_LABEL = {"CoProjNet": "CoProjNet", "XGBoost": "SPIDER-seq"}
SEEDS, FOLDS = (42,43,44), tuple(range(5))
INK, MUTED = "#171717", "#555555"
TARGETS = ()
_DATA = None

def table(name):
    return pd.read_csv(_DATA / (name + '.csv'), float_precision='round_trip')

def load_pr(targets, seeds):
    d = pd.read_parquet(_DATA/'pr_micro_seed42.parquet')
    return d[d.target.isin(targets) & d.seed.isin(seeds)]

def canvas(width_mm, height_mm):
    fig = plt.figure(figsize=(width_mm/25.4,height_mm/25.4), layout='constrained')
    fig.get_layout_engine().set(w_pad=.04,h_pad=.035,wspace=.10,hspace=.08)
    return fig

def draw_target_ap_differences(fig, spec):
    ax = fig.add_subplot(spec)
    
    # 1. 数据提取
    raw = table("target_paired")
    ap_raw = raw.pivot(index="target_name", columns="seed", values="delta_auprc").reindex(TARGETS) * 100
    roc_raw = raw.pivot(index="target_name", columns="seed", values="delta_auroc").reindex(TARGETS) * 100
    
    ap_means = ap_raw.mean(axis=1)
    roc_means = roc_raw.mean(axis=1)
    
    x = np.arange(len(TARGETS))
    width = 0.35 
    offset = width / 2 + 0.01 

    # 2. Nature 级学术配色 (低饱和度、高辨识度的复古蓝红)
    color_ap = "#4C72B0"  
    color_roc = "#C44E52" 

    # 3. 绘制并列垂直双向柱状图
    ax.bar(x - offset, ap_means, width=width, color=color_ap, edgecolor="none", zorder=2)
    ax.bar(x + offset, roc_means, width=width, color=color_roc, edgecolor="none", zorder=2)

    # 4. 叠加 Raw 散点 (Individual seeds)
    for seed in SEEDS:
        ax.scatter(x - offset, ap_raw[seed], s=4.5, facecolor="white", edgecolor=INK, 
                   linewidth=0.4, alpha=0.85, zorder=3)
        ax.scatter(x + offset, roc_raw[seed], s=4.5, facecolor="white", edgecolor=INK, 
                   linewidth=0.4, alpha=0.85, zorder=3)

    # 5. 胜负基准线 (y=0)
    ax.axhline(0, color=INK, lw=0.65, zorder=1)

    # 6. X轴标签处理 (移除百分比，纯 90 度垂直)
    ax.set_xticks(x)
    # ha="center" 配合 90 度旋转，使得文本完美对中刻度线
    ax.set_xticklabels(TARGETS, rotation=90, ha="center", fontsize=6)
    ax.tick_params(axis="x", length=2.5, pad=3)

    # 7. Y轴动态范围控制 (-2 到 最大值+0.1)
    max_val = max(np.nanmax(ap_raw.to_numpy()), np.nanmax(roc_raw.to_numpy()))
    limit_top = np.ceil(max_val) + 0.1 
    ax.set_ylim(-2, limit_top)
    ax.set_ylabel("CoProjNet − SPIDER-seq (pp)")
    ax.tick_params(axis="y", length=2.5, pad=3)

    # 8. 边框极简处理
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # 可选：如果你希望底部的 0 线作为唯一的 X 轴边界，可以将 bottom 也设为 False，
    # 但由于负值存在，保留底边框能够更好地承托脑区文字。

    # panel_title(ax, "Performance gain across targets", bold=True)

    # 9. 精简图例 (AUPRC & AUROC)，置于绘图区正上方避免与 RSP-I 散点碰撞
    handles = [
        Patch(facecolor=color_ap, label="AUPRC"),
        Patch(facecolor=color_roc, label="AUROC"),
        Line2D([], [], marker="o", mfc="white", mec=INK, color="none", 
               lw=0, ms=3, label="Individual seeds")
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
              frameon=False, ncol=3, handletextpad=0.4, columnspacing=1.0, fontsize=6)

def draw_pr_curve(fig, spec):
    ax = fig.add_subplot(spec)
    
    pr = load_pr(("__micro__",), (42,))
    selected = pr.loc[pr.target.eq("__micro__")]
    operating = table("operating_points")
    
    # 1. 采用参考图的经典高对比度蓝红配色
    color_co = "#377EB8"
    color_xgb = "#E41A1C"
    
    for method, color in zip(METHODS, [color_co, color_xgb]):
        trace = selected.loc[selected.model.eq(method) & selected.seed.eq(42)]
        if trace.empty:
            raise ValueError(f"缺少 PR 曲线：{method}/42/__micro__")
        
        ax.step(trace.recall, trace.precision, where="post", color=color, 
                lw=1.0, alpha=0.9, label=METHOD_LABEL[method])
        
        point = operating.loc[operating.model.eq(method) & operating.seed.eq(42) & 
                              operating.policy.eq("primary_0.5")].iloc[0]
        ax.scatter(point.micro_recall, point.micro_precision, facecolor=color, 
                   edgecolor="white", marker="o", s=15, linewidth=0.6, zorder=4)

    ax.set(xlabel="Micro-recall", ylabel="Micro-precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0.0", "0.5", "1.0"])
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0.0", "0.5", "1.0"])
    
    ax.tick_params(axis="both", length=2, pad=2, labelsize=6)
    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # panel_title(ax, "Pooled OOF · seed 42", bold=True)
    
    ax.legend(loc="lower left", frameon=False, handletextpad=0.3, fontsize=6)
    ax.text(0.95, 0.08, "Marker: th=0.5", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=5.5, color=MUTED)

def draw_fold_seed_heatmap(fig, spec):
    ax = fig.add_subplot(spec)
    
    fits = table("fold_paired")
    values = fits.pivot(index="fold_id", columns="seed", values="delta_macro_auprc").reindex(index=FOLDS, columns=SEEDS)
    data = values.to_numpy() * 100
    
    limit = np.ceil(np.nanmax(np.abs(data))) 
    
    im = ax.pcolormesh(
        np.arange(data.shape[1] + 1) - 0.5, 
        np.arange(data.shape[0] + 1) - 0.5, 
        data, 
        cmap="RdBu",      
        vmin=-limit,      
        vmax=limit,       
        edgecolors="white", 
        linewidth=0.5  # 边框稍微改细
    )
    
    ax.invert_yaxis()
    
    for (i, j), val in np.ndenumerate(data):
        text_color = "white" if abs(val) > limit * 0.45 else INK
        # 🚨 核心修复 1：将 .2f 改为 .1f（保留一位小数，如 +2.5），并缩小字号至 5.5
        ax.text(j, i, f"{val:+.1f}", ha="center", va="center", 
                color=text_color, fontsize=5.5)
        
    ax.set_xticks(np.arange(len(SEEDS)))
    ax.set_xticklabels(SEEDS, fontsize=6)
    ax.set_yticks(np.arange(len(FOLDS)))
    ax.set_yticklabels([f"Fold {f}" for f in FOLDS], fontsize=6)
    
    ax.set_xlabel("Training seed", labelpad=2, fontsize=6)
    ax.tick_params(left=False, bottom=False, pad=2)
    
    for spine in ax.spines.values():
        spine.set_visible(False)
        
    # 🚨 核心修复 2：移除 "equal" 限制，改为 "auto" 让矩阵填满扁平的画布
    ax.set_aspect("auto")
    
    # 🚨 核心修复 3：精简过长的图表标题，防止右侧被裁切
    # panel_title(ax, "Paired differences", bold=True)
    
    # 🚨 核心修复 4：瘦身 Colorbar，拉近距离
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, aspect=12, pad=0.03)
    # 精简 Colorbar 标题，防止撑爆右侧边缘
    cbar.set_label("Δ AUPRC (pp)", fontsize=6, labelpad=2)
    cbar.ax.tick_params(length=1.5, pad=1, labelsize=5.5)
    cbar.outline.set_linewidth(0.4)

def draw_benchmark_metrics():
    metric_labels = {
        "macro_auprc": "Macro-AUPRC",
        "macro_auroc": "Macro-AUROC",
        "micro_precision": "Micro-precision",
        "micro_recall": "Micro-recall",
        "micro_f1": "Micro-F1",
    }
    metrics = list(metric_labels)

    method_colors = {
        "CoProjNet": ("CoProjNet", "#377EB8"), 
        "XGBoost": ("SPIDER-seq", "#E41A1C"),     
    }


    # --- 数据读取与校验 ---
    folds = table("fold_seed_average")
    fold_index = pd.RangeIndex(5, name="fold_id")
    fold_scores = {}
    means = {}
    sds = {}

    for method in method_colors:
        scores = folds.loc[folds["model"].eq(method)].set_index("fold_id", verify_integrity=True)
        if not scores.index.sort_values().equals(fold_index):
            raise ValueError(f"{method} 的外折记录不完整。")
        scores = scores.loc[fold_index, metrics] * 100
        if not np.isfinite(scores.to_numpy()).all():
            raise ValueError(f"{method} 的外折分数包含非有限值。")
        fold_scores[method] = scores
        # 计算均值和标准差
        means[method] = scores.mean().to_numpy()
        sds[method] = scores.std(ddof=1).to_numpy()

    # X轴布局调整
    x = np.arange(len(metrics)) * 1.5 
    width = 0.52       # 柱子宽度
    offsets = [-0.27, 0.27] # 组内偏移量，留出极细微的间隙 (0.54 vs 0.52)

    ink, muted = "#000000", "#595959"

    # 2. 全局样式配置 (严格参照 Nature Comm 规范：线宽 0.5-0.75pt，字号 5-7pt)
    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"], # 指定官方首选字体
        "font.size": 7,              # 基础字号限制在 7pt
        "axes.linewidth": 0.6,       # 线宽设定为 0.6pt (符合 0.5-0.75 规范)
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
    }):
        # 尺寸设定为半栏宽图 88mm
        fig, ax = plt.subplots(figsize=(88/25.4, 36/25.4), facecolor="white")
    
        fig.subplots_adjust(left=.14,right=.98,bottom=.33,top=.80)
        # 3. 绘制带有误差棒的柱状图
        for offset, (method, (label, color)) in zip(offsets, method_colors.items()):
            centers = x + offset
        
            # 绘制柱状图，带有黑色细边框，并附加误差棒
            ax.bar(
                centers, 
                means[method], 
                width=width, 
                color=color, 
                edgecolor=ink,       # 柱子黑色细边框
                linewidth=0.6,       # 边框线宽匹配全局
                label=label,
                zorder=2,
                error_kw={
                    "ecolor": ink, 
                    "elinewidth": 0.6, 
                    "capsize": 2, 
                    "capthick": 0.6
                }
            )
        
            # 为了符合 Nature 针对小样本展示原始数据的倾向，在柱子上叠加半透明原始数据点
            # 如果方差极小，这些点会聚集在误差棒附近，但能显示真实的样本量（n=5）
            jitter = np.linspace(-0.1, 0.1, len(fold_index))
            ax.scatter(
                (centers[:, None] + jitter).ravel(),
                fold_scores[method].to_numpy().T.ravel(),
                marker='o', s=4, facecolors='white', edgecolors=ink, 
                linewidths=0.4, zorder=3, alpha=0.7
            )

        # 4. 轴线控制与网格优化
        # 注意：柱状图（Bar Chart）的 Y 轴必须从 0 开始，否则会夸大视觉差异，这是学术作图的铁律
        ax.set(xlim=(x[0] - 1.0, x[-1] + 1.0), ylim=(0, 108), ylabel="Score (%)")
        ax.set_xticks(x)
    
        ax.set_xticklabels(list(metric_labels.values()), rotation=35, ha="right", rotation_mode="anchor")
    
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        # 坐标轴刻度文本降至 6pt
        ax.tick_params(axis="x", length=2.5, pad=3, labelsize=6)
        ax.tick_params(axis="y", length=2.5, pad=3, labelsize=6)
    
        # 移除顶部和右侧边框
        ax.spines[["top", "right"]].set_visible(False)
    
        # 顶部中心单行两列图例，图例字号限制在 7pt 以内，匹配之前的设定
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, 
                  frameon=False, handlelength=1.0, handletextpad=0.4, fontsize=6.5)


    return fig



def draw_section_ap_differences(fig, spec):
    ax = fig.add_subplot(spec)
    sections = table("slice_pair_summary").copy()
    
    # 1. 提取切片编号并严格排序
    sections["slice_num"] = sections["slice"].str.extract(r'(\d+)').astype(int)
    sections = sections.sort_values("slice_num")
    x = sections["slice_num"].to_numpy()
    
    # 2. 提取双指标数据并转换为百分比 (pp)
    auprc_vals = sections["mean"].to_numpy() * 100
    auroc_vals = sections["delta_macro_auroc_mean"].to_numpy() * 100

    # 3. Nature 级学术配色
    color_ap = "#4C72B0"
    color_roc = "#C44E52"

    # 4. 绘制胜负基准线 (y=0)
    ax.axhline(0, color=INK, lw=0.6, zorder=1)

    # 5. 绘制序列波动趋势图 (调细折线线宽，突出数据点)
    # 将 lw 从 1.2 降至 0.8，点边框 mew 降至 0.6
    ax.plot(x, auprc_vals, marker='o', markersize=3.5, mfc="white", mec=color_ap, mew=0.6, 
            color=color_ap, lw=0.8, alpha=0.9, label="AUPRC", zorder=3)
    ax.plot(x, auroc_vals, marker='o', markersize=3.5, mfc="white", mec=color_roc, mew=0.6, 
            color=color_roc, lw=0.8, alpha=0.9, label="AUROC", zorder=3)

    # 6. 🚨 修复 X 轴标签重叠问题
    ticks = np.arange(5, x.max() + 1, 5).tolist()
    if 1 not in ticks:
        ticks.insert(0, 1)
    
    # 确保终点显示且不重叠：如果最大值(36)和前一个刻度(35)距离小于3，删掉前一个刻度
    if x.max() not in ticks:
        if (x.max() - ticks[-1]) < 3:
            ticks.pop()
        ticks.append(x.max())
        
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:02d}" for t in ticks], fontsize=6)
    ax.set(xlim=(0.5, x.max() + 0.5)) 
    ax.set_xlabel("Section ID", labelpad=3)

    # 7. Y轴范围与标签
    y_max = max(np.nanmax(auprc_vals), np.nanmax(auroc_vals))
    limit_top = np.ceil(y_max) + 0.5
    
    ax.set_ylim(-2, limit_top)
    ax.set_ylabel("CoProjNet − SPIDER-seq (pp)", labelpad=2)
    ax.tick_params(axis="y", length=2.5, pad=2)
    ax.tick_params(axis="x", length=2.5, pad=2)

    # 8. 边框极简处理
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # 9. 顶部右侧图例 (优化位置，避免阻挡数据)
    handles = [
        Line2D([], [], marker="o", mfc="white", mec=color_ap, color=color_ap, lw=0.8, ms=3.5, label="AUPRC"),
        Line2D([], [], marker="o", mfc="white", mec=color_roc, color=color_roc, lw=0.8, ms=3.5, label="AUROC")
    ]
    # 利用 bbox_to_anchor 将图例移至绘图区正上方，彻底解决穿模风险
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=2, 
              handletextpad=0.4, columnspacing=1.5, fontsize=6.5)


STYLE={'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],
       'font.size':6.5,'axes.labelsize':6.5,'axes.titlesize':7,'xtick.labelsize':6,'ytick.labelsize':6,
       'legend.fontsize':6,'axes.linewidth':.55,'axes.spines.top':False,'axes.spines.right':False,
       'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.5,'ytick.major.size':2.5,
       'axes.labelcolor':INK,'text.color':INK,'figure.facecolor':'white'}
DISPLAY_NAMES={'Full':'CoProjNet','CoProjNet':'CoProjNet','XGBoost':'SPIDER-seq'}

def _prepare_plot_data(data_dir,output_dir):
    global _DATA,TARGETS
    _DATA=Path(data_dir)/'manuscript_figures/t1'
    verify_inputs(_DATA)
    config=json.loads((_DATA/'config.json').read_text())
    TARGETS=tuple(config['target_names'])
    assert len(TARGETS)==15 and tuple(config['training_seeds'])==SEEDS
    paired=table('fold_paired');folds=table('fold_seed_average')
    assert len(paired)==15 and len(folds)==10
    means=folds.groupby('model').macro_auprc.mean()
    np.testing.assert_allclose(means.loc[['CoProjNet','XGBoost']],[.468102,.447602],atol=2e-6)
    sections=table('slice_pair_summary')
    assert len(sections)==36 and sections['slice'].is_unique
    assert np.isfinite(sections[['mean','delta_macro_auroc_mean']]).all().all()
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'numerical_QA.json').write_text(json.dumps(dict(
        macro_auprc={DISPLAY_NAMES[k]:v for k,v in means.items()},folds=5,seeds=list(SEEDS),
        PR_curve_seed=42,PR_curve_scope='pooled out-of-fold micro PR',
        section_count=len(sections),plotted_fold_seed_pairs=len(paired),
        positive_fold_seed_pairs=int(paired.delta_macro_auprc.gt(0).sum())),indent=2))
    return out

def plot_overall_performance(data_dir,output_dir):
    out=_prepare_plot_data(data_dir,output_dir)
    with plt.rc_context(STYLE):
        return export(draw_benchmark_metrics(),out,'Fig2b_benchmark_key_metrics')

def _plot_single(data_dir,output_dir,draw,width,height,name):
    out=_prepare_plot_data(data_dir,output_dir)
    with plt.rc_context(STYLE):
        fig=canvas(width,height)
        draw(fig,fig.add_gridspec(1,1)[0,0])
        return export(fig,out,name)

def plot_target_gains(data_dir,output_dir):
    return _plot_single(data_dir,output_dir,draw_target_ap_differences,84,40,'Fig2c_target_performance_gains')

def plot_section_gains(data_dir,output_dir):
    return _plot_single(data_dir,output_dir,draw_section_ap_differences,84,40,'Fig2d_section_performance_gains')

def plot_precision_recall(data_dir,output_dir):
    return _plot_single(data_dir,output_dir,draw_pr_curve,60,40,'Fig2e_pr_curve_seed42')

def plot_fold_seed_gains(data_dir,output_dir):
    return _plot_single(data_dir,output_dir,draw_fold_seed_heatmap,60,40,'Fig2g_fold_seed_ap_gains')


def benchmark_metrics(pfc):
    """Evaluate the stored scores and expose the standard display names."""
    from ..benchmark import full_benchmark
    frame,target,summary=full_benchmark(pfc)
    expected=pd.read_csv(pfc['root']/'reference_checks/overall_summary.csv').set_index('model')
    for method,reference in [('Full','CoProjNet'),('XGBoost','XGBoost')]:
        for metric,column in [('macro_ap','macro_auprc_mean'),('macro_auc','macro_auroc_mean'),('micro_ap','micro_auprc_mean')]:
            np.testing.assert_allclose(summary.loc[method,metric],expected.loc[reference,column],atol=1e-7)
    frame=frame.assign(method=frame.method.map(DISPLAY_NAMES))
    target=target.assign(method=target.method.map(DISPLAY_NAMES))
    summary=summary.rename(index=DISPLAY_NAMES)
    summary.index.name='model'
    return frame,target,summary

def saved_predictions(pfc,method,seed):
    from ..benchmark import prediction
    return prediction(pfc,{'CoProjNet':'Full','SPIDER-seq':'XGBoost'}[method],seed)

def format_training_summary(fit_record,fold,seed):
    """Return a concise, reader-facing summary of a completed CoProjNet fit."""
    return pd.DataFrame([
        {
            'model': 'CoProjNet',
            'fold': int(fold),
            'seed': int(seed),
            'best_epoch': int(fit_record['best_epoch']),
            'validation_macro_auprc': round(float(fit_record['validation_macro_ap']), 4),
            'trainable_parameters': int(fit_record['parameter_count']),
            'device': str(fit_record['device']),
            'elapsed_min': round(float(fit_record['elapsed_seconds']) / 60.0, 1),
        }
    ]).set_index('model')

from contextlib import contextmanager,redirect_stdout
import re,sys,warnings

class _ProgressDisplay:
    def __init__(self,stream):self.stream=stream;self.pending=''
    def write(self,text):
        self.pending+=text
        while '\n' in self.pending:
            line,self.pending=self.pending.split('\n',1)
            if line.startswith('Replaying previously completed TUTORIAL fit'):
                run_name=line.rsplit(':',1)[-1].strip()
                m=re.fullmatch(r'Full_fold(\d+)_seed(\d+)',run_name)
                if m:
                    line=f'Loaded completed CoProjNet checkpoint (fold {m.group(1)}, seed {m.group(2)}).'
                else:
                    line='Loaded completed CoProjNet training run: '+run_name
            if line.startswith('Fitting Full '):
                line='Fitting CoProjNet '+line[len('Fitting Full '):]
            if line.startswith('XGBoost '):line='SPIDER-seq '+line[len('XGBoost '):]
            self.stream.write(line+'\n')
        return len(text)
    def flush(self):
        if self.pending:self.stream.write(self.pending);self.pending=''
        self.stream.flush()

@contextmanager
def training_progress():
    progress=_ProgressDisplay(sys.stdout)
    with redirect_stdout(progress):
        try:yield
        finally:progress.flush()

def train_spider_seq(pfc,run_folder,fold,seed):
    from ..modeling import train_xgboost
    with training_progress(),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Your system has an old version of glibc.*',category=FutureWarning)
        return train_xgboost(pfc,run_folder,fold,seed)
