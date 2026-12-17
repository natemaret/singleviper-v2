"""Tables, figures, and an unselected readout of all proposal experiments."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

PRIMARY = ["Expression LR", "Expression matched LR", "Activity LR", "Combined LR", "SingleR"]
COLORS = {"Expression LR": "#168A88", "Expression matched LR": "#7DAD65", "Activity LR": "#6654C0",
          "Combined LR": "#C46A30", "SingleR": "#333333", "Activity signed LR": "#B663B5",
          "Combined signed LR": "#D99845", "SingleViper correlation": "#8993A2"}


def save(fig, directory, name):
    directory = Path(directory)
    for extension in ["png", "svg"]:
        fig.savefig(directory / f"{name}.{extension}", bbox_inches="tight")
    plt.show()


def baseline(results, directory):
    data = results["metrics"].query("experiment == 'baseline'").set_index("method")
    order = PRIMARY + ["Activity signed LR", "Combined signed LR", "SingleViper correlation"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(axes, ["macro_f1", "macro_ap"], ["Held-out macro F1", "Held-out macro average precision"]):
        values = data.loc[order, metric]
        ax.barh(np.arange(len(order)), values, color=[COLORS[m] for m in order])
        ax.set(yticks=np.arange(len(order)), yticklabels=order, xlim=(0, 1.04), title=title)
        ax.invert_yaxis()
        for i, value in enumerate(values):
            ax.text(min(value+.01, .95), i, f"{value:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    save(fig, directory, "01_original_count_comparison")
    return data[["accuracy", "macro_f1", "macro_ap", "macro_pr_auc", "n_features", "selected_C"]]


def curve(results, directory, experiment, *, name, title, methods=PRIMARY, depth=None):
    frame = results["summary"].query("experiment == @experiment")
    if depth is not None:
        frame = frame[frame.depth == depth]
    labels = experiment in ["label_efficiency", "strict_data_efficiency", "label_query_depth"]
    x = "n_labels_per_class" if labels else "depth"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for method in methods:
        data = frame[frame.method == method].sort_values(x)
        for ax, metric in zip(axes, ["macro_f1_mean", "effective_macro_ap_mean"]):
            ax.plot(data[x], data[metric], marker="o", ms=3, color=COLORS[method], label=method)
            if metric == "macro_f1_mean":
                sd = data.macro_f1_sd.fillna(0)
                ax.fill_between(data[x], np.maximum(0,data[metric]-sd), np.minimum(1,data[metric]+sd), color=COLORS[method], alpha=.10)
    for ax, metric in zip(axes, ["Macro F1 (shading: repeat SD)", "Macro AP (failure utility = 0)"]):
        ax.set(xlabel="Labeled training cells per class" if labels else "Exact RNA UMIs per cell",
               ylabel=metric, ylim=(0, 1.02), xscale="log")
        if labels:
            ax.set_xticks([5, 10, 20, 40, 60], labels=[5, 10, 20, 40, 60])
        else:
            ax.invert_xaxis()
            ax.set_xticks([2000, 1000, 500, 250, 100, 50, 20], labels=[2000, 1000, 500, 250, 100, 50, 20])
        ax.grid(axis="y", alpha=.15)
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    save(fig, directory, name)
    return frame[["depth", "n_labels_per_class", "method", "macro_f1_mean", "macro_f1_sd",
                  "macro_ap_mean", "macro_pr_auc_mean", "fit_success_rate"]]


def label_depth_interaction(results, directory):
    summary = results["summary"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for panel,(ax, depth, title) in enumerate(zip(axes, [0, 500, 100], ["Original test RNA", "500 test UMIs", "100 test UMIs"])):
        experiment = "label_efficiency" if depth == 0 else "label_query_depth"
        data = summary.query("experiment == @experiment and depth == @depth")
        matrix = data.pivot(index="method", columns="n_labels_per_class", values="macro_f1_mean").reindex(PRIMARY)
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set(yticks=np.arange(len(matrix)), yticklabels=matrix.index if panel==0 else [""]*len(matrix),
               xticks=np.arange(len(matrix.columns)), xticklabels=matrix.columns,
               xlabel="Labels per class", title=title)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", color="white" if value < .55 else "black", ha="center", va="center", fontsize=8)
    fig.subplots_adjust(left=.18, right=.88, wspace=.12, bottom=.15, top=.85)
    color_ax=fig.add_axes([.91,.2,.015,.6])
    fig.colorbar(im,cax=color_ax,label="Mean macro F1")
    save(fig, directory, "04_label_budget_by_test_depth")


def feasibility(results, directory):
    summary = results["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for panel,(ax, experiment, x, title) in enumerate([
        (axes[0], "reference_depth", "depth", "Reference RNA depth"),
        (axes[1], "strict_data_efficiency", "n_labels_per_class", "Strict training RNA-pool size")]):
        data = summary.query("experiment == @experiment")
        matrix = data.pivot(index="method", columns=x, values="fit_success_rate").reindex(PRIMARY)
        if x == "depth":
            matrix = matrix.reindex(columns=sorted(matrix.columns, reverse=True))
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap="YlGn", aspect="auto")
        ax.set(yticks=np.arange(len(matrix)), yticklabels=matrix.index if panel==0 else [""]*len(matrix),
               xticks=np.arange(len(matrix.columns)), xticklabels=matrix.columns, title=title,
               xlabel="UMIs per training cell" if x == "depth" else "RNA cells and labels per class")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j,i,f"{matrix.iloc[i,j]:.0%}",ha="center",va="center",fontsize=8)
    fig.subplots_adjust(left=.18,right=.88,wspace=.2,bottom=.18,top=.85)
    color_ax=fig.add_axes([.91,.2,.015,.6])
    fig.colorbar(im,cax=color_ax,label="Successful-fit fraction")
    save(fig, directory, "07_network_and_classifier_feasibility")


def signed_sensitivity(results, directory):
    summary = results["summary"]
    methods = ["Expression LR", "Activity LR", "Activity signed LR", "Combined LR", "Combined signed LR"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    specifications = [("label_efficiency", "n_labels_per_class", "Label efficiency"),
                      ("query_depth", "depth", "Test UMI depth"),
                      ("reference_depth", "depth", "Reference UMI depth"),
                      ("matched_depth", "depth", "Matched training/test UMI depth"),
                      ("strict_data_efficiency", "n_labels_per_class", "Strict RNA-data efficiency")]
    for ax, (experiment,x,title) in zip(axes.flat,specifications):
        data = summary.query("experiment == @experiment")
        for method in methods:
            frame = data[data.method==method].sort_values(x)
            ax.plot(frame[x],frame.macro_f1_mean,marker="o",ms=3,color=COLORS[method],
                    ls="--" if "signed" in method else "-",label=method)
        ax.set(xscale="log",ylim=(0,1.02),ylabel="Mean macro F1",title=title,
               xlabel="Labels per class" if x=="n_labels_per_class" else "Exact UMIs per cell")
        if x=="depth": ax.invert_xaxis()
        else: ax.set_xticks([5,10,20,40,60],labels=[5,10,20,40,60])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0,0].legend(frameon=False,fontsize=8,loc="lower left")
    axes.flat[-1].set_visible(False)
    fig.tight_layout()
    save(fig,directory,"08_signed_regulon_sensitivity")


def paired_advantages(results,directory):
    data=results["intervals"]
    combinations=[("Activity LR","Expression LR"),("Combined LR","Expression LR"),
                  ("Activity LR","Expression matched LR"),("Combined LR","SingleR")]
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,experiment,x,title in [(axes[0],"label_efficiency","n_labels_per_class","Labeled-cell budget"),
                                  (axes[1],"query_depth","depth","Test UMI depth")]:
        for i,(candidate,baseline) in enumerate(combinations):
            frame=data.query("experiment==@experiment and candidate==@candidate and baseline==@baseline").sort_values(x)
            ax.plot(frame[x],frame.delta_macro_f1,marker="o",ms=3,label=f"{candidate} − {baseline}",color=plt.get_cmap("tab10")(i))
            ax.fill_between(frame[x],frame.CI_low,frame.CI_high,alpha=.12,color=plt.get_cmap("tab10")(i))
        ax.axhline(0,color=".4",ls="--",lw=1)
        ax.set(xscale="log",ylabel="Paired Δ macro F1; pointwise 95% intervals",title=title,
               xlabel="Labels per class" if x=="n_labels_per_class" else "Exact test UMIs per cell")
        if x=="depth":ax.invert_xaxis()
        else:ax.set_xticks([5,10,20,40,60],labels=[5,10,20,40,60])
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(frameon=False,fontsize=7)
    fig.tight_layout()
    save(fig,directory,"09_paired_activity_and_hybrid_advantages")
    return data.query("CI_low>0").sort_values(["candidate","experiment","depth","n_labels_per_class"])


def per_class(results,directory):
    data=results["per_class"]
    fig,axes=plt.subplots(1,4,figsize=(16,4))
    conditions=[("baseline",0,60,"Original counts; 60 labels"),
                ("label_efficiency",0,5,"5 labels per class"),
                ("query_depth",100,60,"100 test UMIs"),
                ("reference_depth",250,60,"250 reference UMIs")]
    for panel,(ax,(experiment,depth,size,title)) in enumerate(zip(axes,conditions)):
        frame=data.query("experiment==@experiment and depth==@depth and n_labels_per_class==@size")
        matrix=frame.groupby(["method","class"]).recall.mean().unstack().reindex(PRIMARY)
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap="viridis",aspect="auto")
        ax.set(yticks=np.arange(len(matrix)),yticklabels=matrix.index if panel==0 else [""]*len(matrix),
               xticks=np.arange(len(matrix.columns)),xticklabels=matrix.columns,title=title)
        ax.tick_params(axis="x",rotation=30)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value=matrix.iloc[i,j]
                ax.text(j,i,f"{value:.2f}",ha="center",va="center",fontsize=7,color="white" if value<.55 else "black")
    fig.subplots_adjust(left=.14,right=.88,wspace=.2,bottom=.2,top=.85)
    color_ax=fig.add_axes([.91,.2,.015,.6])
    fig.colorbar(im,cax=color_ax,label="Mean per-phenotype recall")
    save(fig,directory,"10_per_phenotype_recall")


def interpretation(results,directory):
    metrics,summary,intervals=results["metrics"],results["summary"],results["intervals"]
    base=metrics.query("experiment=='baseline'").set_index("method")
    label=summary.query("experiment=='label_efficiency' and depth==0 and n_labels_per_class==5").set_index("method")
    positive=intervals.query("candidate=='Activity LR' and baseline=='Expression LR' and CI_low>0")
    combined=intervals.query("candidate=='Combined LR' and baseline=='Expression LR' and CI_low>0")
    matched=intervals.query("candidate=='Activity LR' and baseline=='Expression matched LR' and CI_low>0")
    signed_full=intervals.query("candidate=='Activity signed LR' and baseline=='Expression LR' and CI_low>0")
    signed_matched=intervals.query("candidate=='Activity signed LR' and baseline=='Expression matched LR' and CI_low>0")
    test250=summary.query("experiment=='query_depth' and depth==250").set_index("method")
    matched250=summary.query("experiment=='matched_depth' and depth==250").set_index("method")
    statement=("Some settings show a positive activity increment under the exploratory pointwise intervals. "
               "Their conditions are listed explicitly; the many comparisons and shared test cohort limit confirmation."
               if len(positive) or len(combined) else
               "The primary activity and combined models have no conditions with a paired pointwise 95% macro-F1 interval entirely above the full-expression model.")
    lines=[f"**Original-count result:** expression LR macro F1 **{base.loc['Expression LR','macro_f1']:.3f}**, "
           f"activity LR **{base.loc['Activity LR','macro_f1']:.3f}**, combined LR **{base.loc['Combined LR','macro_f1']:.3f}**, "
           f"SingleR **{base.loc['SingleR','macro_f1']:.3f}**. The earlier activity-correlation rule scores "
           f"**{base.loc['SingleViper correlation','macro_f1']:.3f}**.",
           f"**Conditional test-depth robustness:** with clean training RNA and 250 test UMIs, mean macro F1 is "
           f"**{test250.loc['Expression LR','macro_f1_mean']:.3f}** for full expression, "
           f"**{test250.loc['Activity LR','macro_f1_mean']:.3f}** for positive activity, "
           f"**{test250.loc['Activity signed LR','macro_f1_mean']:.3f}** for signed activity, "
           f"**{test250.loc['Expression matched LR','macro_f1_mean']:.3f}** for matched expression, and "
           f"**{test250.loc['SingleR','macro_f1_mean']:.3f}** for SingleR. "
           "This illustrates an activity advantage over the fixed expression logistic models under sparse-test measurement shift; "
           "the signed variant provides the clearest evidence beyond feature-count reduction.",
           f"**Matched-depth control:** when both training and test cells have 250 UMIs, full-expression LR is "
           f"**{matched250.loc['Expression LR','macro_f1_mean']:.3f}** and signed activity LR is "
           f"**{matched250.loc['Activity signed LR','macro_f1_mean']:.3f}**. "
           "The test-only robustness result does not establish general activity superiority when the training representation must also be learned from sparse RNA.",
           f"**Five labels per class:** mean macro F1 is **{label.loc['Expression LR','macro_f1_mean']:.3f}** for expression, "
           f"**{label.loc['Activity LR','macro_f1_mean']:.3f}** for activity, and "
           f"**{label.loc['Combined LR','macro_f1_mean']:.3f}** for combined features.",
           f"**Advantage audit:** {statement} Activity has **{len(positive)}** such conditions versus full expression, "
           f"combined has **{len(combined)}**, and activity has **{len(matched)}** versus the feature-count-matched expression control. "
           "These are counts of tested settings, not independent replications or multiplicity-corrected discoveries.",
           f"**Signed sensitivity:** signed activity has **{len(signed_full)}** positive pointwise intervals versus full expression "
           f"and **{len(signed_matched)}** versus matched expression. This is the prespecified raw-Spearman signed variant, "
           "rather than the primary positive-edge configuration. Use the all-condition tables to distinguish low-UMI test robustness "
           "from clean-test label efficiency and from performance relative to SingleR.",
           "**Scope:** The common classifier isolates representation choice within this protocol. Label-efficiency curves permit "
           "unlabeled RNA from the 240-cell training pool for every representation; strict-data curves remove that pool. "
           "Strict activity models at 5/10 cells per class cannot build networks under the configured >50-cell metacell threshold. "
           "That is a configuration limit, not a universal minimum for VIPER. Reference-depth failures are retained without full-depth fallbacks.",
           "**Metrics:** Macro F1 is the training-CV selection target and primary classification outcome. Average precision and "
           "trapezoidal PR-AUC are reported separately. SingleR uses its returned per-class correlation scores for these ranking metrics "
           "and fine-tuned labels for classification; those scores are not probabilities and need not have the same ordering as final labels.",
           "**Uncertainty:** Shaded repeat SD and paired cell/draw bootstrap intervals describe this one small, previously examined "
           "four-phenotype cohort. They do not establish donor generalization. The test set has been used in prior exploratory analyses. "
           "All feature maps exclude test RNA, and classifier tuning excludes test labels; the unlabeled training map is fixed across inner "
           "classifier folds in the declared label-efficiency protocol. No representation is selected by the test results. "
           "A final validation should freeze this protocol and use an independent labeled cohort or donor split."]
    text="\n\n".join(lines)
    Path(directory,"INTERPRETATION.md").write_text(text+"\n")
    out={"baseline_macro_f1":base.macro_f1.to_dict(),
         "five_label_macro_f1":label.macro_f1_mean.to_dict(),
         "activity_vs_expression_positive_pointwise_intervals":len(positive),
         "combined_vs_expression_positive_pointwise_intervals":len(combined),
         "activity_vs_matched_expression_positive_pointwise_intervals":len(matched)}
    out.update(signed_vs_expression_positive_pointwise_intervals=len(signed_full),
               signed_vs_matched_expression_positive_pointwise_intervals=len(signed_matched),
               query_250_UMI_macro_F1=test250.macro_f1_mean.to_dict(),
               matched_250_UMI_macro_F1=matched250.macro_f1_mean.to_dict())
    Path(directory,"key_results.json").write_text(json.dumps(out,indent=2)+"\n")
    return text
