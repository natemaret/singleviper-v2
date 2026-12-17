"""Build a standalone notebook covering the proposal's ML experiments."""
from pathlib import Path
import base64
import hashlib
import io
import json
import textwrap
import zipfile
import zlib
import numpy as np
import pandas as pd
from scipy import sparse
import nbformat as nbf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def build():
    original = HERE / ".umi_build"
    metadata = pd.read_csv(original / "cells.tsv", sep="\t", index_col=0)
    genes = np.asarray((original / "genes.txt").read_text().splitlines(), dtype=str)
    counts = sparse.load_npz(original / "human_umi_counts.npz").tocsc()
    adt = pd.read_csv(original / "adt_counts.tsv", sep="\t", index_col=0).loc[:,metadata.index]
    buf = io.BytesIO()
    np.savez_compressed(buf, data=counts.data.astype(np.int32), indices=counts.indices.astype(np.int32),
        indptr=counts.indptr.astype(np.int32), shape=counts.shape, genes=genes,
        cells=metadata.index.to_numpy(dtype=str), labels=metadata.label.to_numpy(dtype=str),
        split=metadata.split.to_numpy(dtype=str), human_umi=metadata.human_umi.to_numpy(dtype=np.int64),
        adt=adt.to_numpy(dtype=np.int32), proteins=adt.index.to_numpy(dtype=str))
    data_bytes = buf.getvalue()
    cache_bytes = zlib.compress((HERE / ".proposal_build/network_bundle.json").read_bytes(),9)
    code_buf = io.BytesIO()
    hashes = {}
    with zipfile.ZipFile(code_buf,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        sources=[(p,"singleviper/"+p.name) for p in sorted((ROOT/"python/src/singleviper").iterdir()) if p.suffix in {".py",".R"}]
        sources += [(HERE/name,name) for name in ["proposal_classifier_benchmark.py","proposal_benchmark_reporting.py"]]
        for path,name in sources:
            content=path.read_bytes()
            archive.writestr(zipfile.ZipInfo(name,date_time=(2026,1,1,0,0,0)),content,
                             compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
            hashes[name]=hashlib.sha256(content).hexdigest()
    code_bytes=code_buf.getvalue()
    previous=json.loads((original/"preparation_manifest.json").read_text())
    manifest={key:previous[key] for key in ["dataset","source_rna_sha256","source_adt_sha256","counts_shape",
        "classes","gating","cohort_rule","split_seed"]}
    manifest.update(experiment="Proposal: controlled logistic classifiers, label learning curves, UMI perturbations, and hybrid features",
        data_sha256=hashlib.sha256(data_bytes).hexdigest(),network_cache_sha256=hashlib.sha256(cache_bytes).hexdigest(),
        code_sha256=hashlib.sha256(code_bytes).hexdigest(),source_hashes=hashes,
        proposal_sha256=hashlib.sha256((ROOT/"proposal.pdf").read_bytes()).hexdigest(),
        label_sizes=[5,10,20,40,60],label_repeats=10,UMI_repeats=5,strict_repeats=5,
        UMI_depths=[2000,1500,1000,750,500,250,100,50,20],C_grid=[.01,.1,1.,10.,100.])
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
    def py(s,**metadata):cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip(),metadata=metadata))
    md('''
    # Does VIPER activity help the same classifier under limited depth or labels?

    This exploratory notebook implements the outstanding experiments in **proposal.pdf**:
    regularized multinomial logistic regression on **expression**, **VIPER activity**,
    and **combined features**; learning curves versus labeled cells; UMI-depth curves;
    a feature-count-matched expression control; and macro-F1, one-vs-rest precision–recall
    metrics, and per-phenotype precision/recall. **SingleR** is an additional baseline.

    **Data:** real CITE-seq CBMC RNA/ADT counts, with **240 training and 120 test cells**
    across four conservative protein-gated phenotypes. These are operational ADT labels,
    not expert-validated annotations. This is the same previously explored cohort, so
    results are exploratory within one study and do not establish donor generalization.

    **Standalone:** counts, labels, protein measurements, condition-specific RNA-trained
    networks, and source code are embedded. Run All with Python 3.10+ and the scientific
    dependencies below. No external dataset download, R, or ARACNe executable is needed.
    All logistic models and SingleR references are trained during execution. The network
    cache contains independently inferred per-condition networks with training-count and
    feature hashes checked at runtime; it never substitutes a full-depth network after
    a low-depth or small-pool failure.
    ''')
    md('''
    ## 1. Dependencies and fixed settings

    The protocol is fixed across all conditions: L2 multinomial logistic regression,
    C ∈ {0.01, 0.1, 1, 10, 100}, three-fold training-only macro-F1 selection, and the
    same fold assignments and tuning budget across representations within a draw.
    The smallest C breaks exact ties. SingleR uses classic markers and fine-tuning.
    ''')
    py('''
    import sys, importlib.util, subprocess
    requirements={"numpy":"numpy>=1.26","pandas":"pandas>=2.0","scipy":"scipy>=1.11",
        "sklearn":"scikit-learn>=1.3","networkx":"networkx>=3.2","matplotlib":"matplotlib>=3.7",
        "singler":"singler==0.5.0","threadpoolctl":"threadpoolctl"}
    missing=[requirement for name,requirement in requirements.items() if importlib.util.find_spec(name) is None]
    if missing:subprocess.check_call([sys.executable,"-m","pip","install",*missing])
    import base64,hashlib,io,json,tempfile,zlib
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from scipy import sparse
    import matplotlib.pyplot as plt
    from threadpoolctl import threadpool_limits
    from IPython.display import display,Markdown

    LABEL_REPEATS,UMI_REPEATS,STRICT_REPEATS=10,5,5
    BOOTSTRAPS=1000
    OUTPUT_DIR=Path.cwd()/"Proposal_expression_activity_combined_results"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"figure.dpi":120,"savefig.dpi":180,
        "axes.spines.top":False,"axes.spines.right":False})
    print("Outputs:",OUTPUT_DIR)
    ''',tags=["parameters"])
    md('''
    ## 2. Load the frozen cohort, paired protein labels, and verified RNA networks

    The 360 cells are unchanged across this experiment. Each phenotype has 60 training
    and 30 test cells. Starting human RNA libraries have ≥2,000 UMIs; thinning always
    samples actual integer molecules without replacement across all human genes.
    Full-library log1p(CPM) normalization precedes training-only variable-gene selection.
    Every representation receives the same sampled cells and molecules in a condition.
    ''')
    py("MANIFEST="+repr(manifest)+"\nDATA_B64="+repr(base64.b64encode(data_bytes).decode())+
       "\nNETWORKS_B64="+repr(base64.b64encode(cache_bytes).decode())+
       "\nCODE_B64="+repr(base64.b64encode(code_bytes).decode()),
       tags=["embedded-payload"],jupyter={"source_hidden":True})
    py('''
    data_bytes,cache_bytes,code_bytes=map(base64.b64decode,[DATA_B64,NETWORKS_B64,CODE_B64])
    assert hashlib.sha256(data_bytes).hexdigest()==MANIFEST["data_sha256"]
    assert hashlib.sha256(cache_bytes).hexdigest()==MANIFEST["network_cache_sha256"]
    assert hashlib.sha256(code_bytes).hexdigest()==MANIFEST["code_sha256"]
    _embedded=tempfile.TemporaryDirectory(prefix="singleviper-proposal-")
    code_zip=Path(_embedded.name)/"source.zip"
    code_zip.write_bytes(code_bytes)
    sys.path.insert(0,str(code_zip))
    for name in list(sys.modules):
        if name=="singleviper" or name.startswith("singleviper.") or name in ["proposal_classifier_benchmark","proposal_benchmark_reporting"]:
            del sys.modules[name]
    from singleviper import ExpressionMatrix
    from proposal_classifier_benchmark import run_experiments
    import proposal_benchmark_reporting as report
    cache=json.loads(zlib.decompress(cache_bytes))
    with np.load(io.BytesIO(data_bytes),allow_pickle=False) as payload:
        raw=sparse.csc_matrix((payload["data"],payload["indices"],payload["indptr"]),shape=tuple(payload["shape"]))
        genes=pd.Index(payload["genes"]);ids=pd.Index(payload["cells"],name="cell")
        metadata=pd.DataFrame({"label":payload["labels"],"split":payload["split"],"human_umi":payload["human_umi"]},index=ids)
        adt=pd.DataFrame(payload["adt"].T,index=ids,columns=payload["proteins"])
    counts=ExpressionMatrix(raw,genes,ids)
    np.testing.assert_array_equal(np.asarray(raw.sum(axis=0)).ravel(),metadata.human_umi)
    transformed=np.log1p(adt.astype(float))
    clr=transformed.sub(transformed.mean(axis=1),axis=0)
    non_t=(clr.CD19<.5)&(clr.CD14<1.5)&(clr.CD56<1.5)
    gates={"CD4 T":(clr.CD3>1.5)&(clr.CD4>1.5)&(clr.CD8<.5)&non_t,
        "CD8 T":(clr.CD3>1.5)&(clr.CD8>1.5)&(clr.CD4<.5)&non_t,
        "B":(clr.CD19>1.5)&(clr.CD3<.5)&(clr.CD14<1.5)&(clr.CD56<1.5),
        "Monocyte":(clr.CD14>1.5)&(clr.CD3<.5)&(clr.CD19<.5)&(clr.CD56<1.5)}
    for label,gate in gates.items():assert gate.loc[metadata.index[metadata.label==label]].all()
    assert (metadata.human_umi>=2000).all()
    display(pd.crosstab(metadata.label,metadata.split))
    display(metadata.groupby("split").human_umi.agg(["min","median","max"]))
    print("Training-RNA network conditions:",len(cache["records"]))
    metadata.to_csv(OUTPUT_DIR/"cohort.csv")
    (OUTPUT_DIR/"data_and_code_manifest.json").write_text(json.dumps(MANIFEST,indent=2)+"\\n")
    ''')
    md('''
    ## 3. Models and the meaning of sample efficiency

    **Primary common-classifier models:** 3,000-gene expression LR; expression LR with
    the same number of genes as activity dimensions; positive-edge VIPER activity LR;
    and expression + activity LR. SingleR is an additional reference baseline. The
    earlier nearest-reference activity correlation rule is retained for context.

    **Declared sensitivity:** activity and combined LR with the same ARACNe edges but
    raw Spearman TF-target signed modes estimated from training RNA. This differs from
    the current positive-edge configuration and from mixture-derived TF modes. Both
    variants are reported; no per-condition winner is chosen to replace the primary.

    Each classifier standardizes features inside its labeled CV folds. Each block is
    divided by √(number of features), so the two combined blocks have equal total
    training variance and one large block cannot dominate by feature count alone.
    The relative block weight is fixed at one, not optimized against test performance.

    **Label efficiency:** learn the feature map from the fixed 240-cell **unlabeled
    training RNA pool**, then reveal 5/10/20/40/60 labels per class, with ten nested
    sampling repeats. All representations have access to that training RNA pool;
    SingleR gets only the selected labeled reference cells. The unsupervised RNA map
    is fixed across inner classifier CV folds; scalers and classifier fitting use
    only the labeled training folds. No test RNA or test labels enter those fits.

    **Strict data efficiency:** only the selected RNA cells and their labels are
    available. Rebuild variance features, TF detection, metacells, ARACNe, signatures,
    and activities for each selected pool, with five repeats. With 5/10 cells per
    class, the 20/40-cell pool fails the inherited **>50-cell metacell eligibility**
    setting. That is a configured pipeline constraint, not a universal limit on VIPER.

    At 60 labels per class every repeat contains the entire training set; the same
    fitted full-training models are reused. Those repeated rows are not independent
    fits or biological replicates. Test cells remain fixed across all learning curves.
    ''')
    md('''
    ## 4. Run the proposal experiments

    1. Original counts and all 60 labels per class.
    2. **Test-only UMI thinning:** nine depths, five repeats; training models fixed.
    3. **Label efficiency:** five label counts, ten nested repeats, clean test RNA.
    4. **Joint label/test sparsity:** the same labeled fits evaluated at 500 and 100
       test UMIs, with ten paired molecule/label draws.
    5. **Reference-only UMI thinning:** nine depths, five repeats; current-depth
       features/networks/activities and all classifiers reconstructed/refitted;
       test RNA stays at original counts.
       Those same fits also evaluate **matched train/test UMI depth** to distinguish
       a representation effect from clean-training/sparse-test distribution shift.
    6. **Strict RNA-pool efficiency:** five sample sizes, five repeats, clean test RNA.

    Per-depth networks from the earlier reference experiment are reused only after
    exact training-count, feature, and network checksum verification. Ten new strict
    80/160-cell networks were inferred for this notebook's frozen subsets. All
    supervised classifiers and activity scores are freshly computed here.

    **Metrics:** macro F1 is primary. Macro one-vs-rest **average precision (AP)** and
    **trapezoidal PR-AUC** are separately reported from continuous per-class scores,
    along with per-class precision/recall and accuracy. SingleR ranking scores are its
    returned correlations, while its predicted labels use fine-tuning; they are not
    probabilities. Failed models return Unassigned, contributing zero F1/accuracy.
    Their AP/PR-AUC is undefined; effective aggregate ranking metrics explicitly assign
    zero operational utility. No full-depth activity or expression-only hybrid fallback
    is used. The feature-matched control is unavailable when no activity dimension exists.
    ''')
    py('''
    # This cell performs all model fitting; progress.json is updated during the run.
    with threadpool_limits(limits=2):
        R=run_experiments(counts,metadata,cache,OUTPUT_DIR,label_repeats=LABEL_REPEATS,
            umi_repeats=UMI_REPEATS,strict_repeats=STRICT_REPEATS,bootstraps=BOOTSTRAPS)
    print("Classifier training contexts:",R["manifest"]["n_classifier_contexts"])
    print("Method fit attempts:",R["manifest"]["n_method_fit_attempts"])
    print("Evaluated method/condition rows:",len(R["metrics"]))
    print("Paired test prediction records:",len(R["predictions"]))
    print("Convergence warnings:",R["manifest"]["convergence_warning_count"])
    assert R["manifest"]["test_hash_unchanged"] and R["manifest"]["test_ids_unchanged"]
    ''')
    md('''
    ## 5. Original-count comparison

    This directly compares feature representations with the same classifier and
    training labels. The feature-count control separates a small representation from
    a regulator-specific representation. The original SingleViper correlation rule
    indicates how changing the downstream classifier changes the activity result.
    ''')
    py('''
    display(report.baseline(R,OUTPUT_DIR).round(4))
    ''')
    md('''
    ## 6. Learning curves: how many labels are needed?

    The feature map is fixed using training RNA; only available supervised labels
    change. Shading is sampling-repeat **SD**, not a donor confidence interval. The
    target table reports the minimum **tested** label count reaching mean macro-F1
    ≥0.90 with all fits successful. Unreached targets stay missing; no interpolation
    or favorable extrapolation is used.
    ''')
    py('''
    display(report.curve(R,OUTPUT_DIR,"label_efficiency",name="02_label_efficiency",
        title="Fewer labels with a fixed unlabeled training-RNA pool").round(4))
    display(R["thresholds"].query("experiment=='label_efficiency'"))
    ''')
    md('''
    ## 7. Robustness to sparse test RNA

    All methods are trained at original reference depth, then see the identical thinned
    test cells at each depth. This measures prediction under measurement-depth shift.
    Regularization is selected on original-depth training data; it is not retuned
    separately using test-depth labels. A robustness advantage here need not imply an
    advantage when both training and test data come from a matched low-depth regime.
    ''')
    py('''
    display(report.curve(R,OUTPUT_DIR,"query_depth",name="03_test_UMI_depth",
        title="Test-only UMI thinning; training RNA and classifiers fixed").round(4))
    ''')
    md('''
    ## 8. Does a limited label budget change the depth result?

    The same nested labeled fits are evaluated on original test RNA and at 500/100
    test UMIs. Cell identities are fixed. Every representation sees the same molecule
    draw within a repeat; no model is refitted from test measurements.
    ''')
    py('''
    report.label_depth_interaction(R,OUTPUT_DIR)
    ''')
    md('''
    ## 9. Noisy training RNA with clean test cells

    Each exact reference molecule draw has its own training feature selection,
    network, reference scaler, activities, and freshly tuned classifier. The saved
    network cache verifies the matching training count/feature identity before use.
    The original test counts are checked by hash throughout the experiment. All
    failed configurations remain in the denominators.
    ''')
    py('''
    display(report.curve(R,OUTPUT_DIR,"reference_depth",name="05_reference_UMI_depth",
        title="Reference-only UMI thinning; original test RNA").round(4))
    display(report.curve(R,OUTPUT_DIR,"matched_depth",name="05b_matched_UMI_depth",
        title="Training and test RNA thinned to the same UMI depth").round(4))
    ''')
    md('''
    ## 10. Smaller total RNA training pools

    This sensitivity removes the unlabeled training-RNA pool. At 5/10 cells per class,
    activity-dependent models and the dimension-matched control are unavailable under
    the inherited metacell-size requirement. Their zero utility is an operational
    failure, not a fitted classifier making ordinary incorrect predictions. The
    expression model and SingleR can still be trained on those small pools.
    ''')
    py('''
    display(report.curve(R,OUTPUT_DIR,"strict_data_efficiency",name="06_strict_RNA_data_efficiency",
        title="All training RNA and labels restricted to selected cells").round(4))
    report.feasibility(R,OUTPUT_DIR)
    ''')
    md('''
    ## 11. Signed-mode sensitivity and per-phenotype effects

    Both activity variants are displayed across every setting. The signed curves
    are a declared algorithmic sensitivity; their best settings do not replace
    primary positive-mode results. Per-class metrics are saved for every condition,
    and recall is visualized for four fixed comparison settings.
    ''')
    py('''
    report.signed_sensitivity(R,OUTPUT_DIR)
    report.per_class(R,OUTPUT_DIR)
    ''')
    md('''
    ## 12. Paired advantage audit and curve-level summaries

    Differences compare methods on the same cells and sampling draws. The 95%
    intervals resample draw IDs and test cells within class, retaining pairing and
    averaging the per-draw macro-F1 difference. These are **exploratory pointwise
    intervals**, with no multiple-comparison correction or independent-donor claim.
    All positive intervals are listed, including sensitivity variants and restricted
    comparators, so an advantage over a small-gene control cannot be mistaken for an
    advantage over the full-expression classifier or SingleR.

    Curve summaries give equal weight to the explicitly tested settings, not a
    population-weighted deployment estimate. Individual curves and failure rates
    remain necessary to interpret those averages.
    ''')
    py('''
    display(report.paired_advantages(R,OUTPUT_DIR).round(4))
    display(R["curve_summary"].round(4))
    ''')
    md('''
    ## 13. What did the experiments show?

    The following text is calculated from this run. This is one small, previously
    examined study, with broad protein-gated labels and no donor-level split. Network
    priors, feature dimensions, reference scaling, depth shifts, and classifier
    regularization are all part of the tested configuration. Any narrow advantage
    should be checked on an independent cohort after freezing the analysis.
    ''')
    py('''
    display(Markdown(report.interpretation(R,OUTPUT_DIR)))
    print("Saved all predictions, per-class metrics, CV choices, failed fits, paired intervals, and PNG/SVG figures to:",OUTPUT_DIR)
    ''')
    md('''
    ## Sources and rebuilding inputs

    - [Original CITE-seq study, GSE100866](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE100866).
    - [Regularized logistic regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html),
      [average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html),
      and [training-only preprocessing guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
    - [Maintained Python SingleR implementation](https://github.com/SingleR-inc/singler-py).

    `prepare_proposal_benchmark.py` verifies the previous reference-depth networks and
    infers the strict sample-size networks using the local ARACNe3 binary. Its caches
    are frozen into this notebook by `build_proposal_benchmark.py`. The embedded
    `proposal_classifier_benchmark.py` performs all scoring, classifier fitting, and
    evaluation; `proposal_benchmark_reporting.py` creates tables and figures. No
    companion file or original filesystem path is needed to rerun this notebook.
    The code, data, network bundle, and proposal source hashes are recorded in the manifest.
    ''')
    nb=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.10"},"proposal_benchmark_manifest":manifest})
    path=HERE/"Proposal_expression_activity_combined.ipynb"
    nbf.validate(nb);nbf.write(nb,path)
    (HERE/"proposal_benchmark_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Built",path,"MB:",round(path.stat().st_size/1e6,2))


if __name__=="__main__":build()
