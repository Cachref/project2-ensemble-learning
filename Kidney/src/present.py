"""Generate the presentation HTML, editable scientific draft and plots from the fold results."""
import base64
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from data import FILES
from experiment import ROOT, OUT
from sklearn.metrics import confusion_matrix

def main():
    f=pd.read_csv(OUT/'folds.csv')
    summary=pd.read_csv(OUT/'summary.csv')
    xai=pd.read_csv(OUT/'xai.csv').groupby(['view','feature']).auc_drop.mean().mul(100)
    pairs=pd.read_csv(OUT/'paired_week11.csv')
    predictions=pd.read_csv(OUT/'predictions.csv')
    warnings=int(pd.read_csv(OUT/'tuning.csv').convergence_warnings.sum())
    clean=summary.query("condition=='clean'").set_index(['view','model'])
    stress=summary.query("condition=='masked20'").set_index(['view','model'])
    def pct(x): return f'{100*x:.2f}%'
    def pp(x): return f'{100*x:+.2f} pp'
    model='Extra Trees'
    d14=clean.loc['D14'].sort_values('accuracy',ascending=False)
    best=d14.index[0]
    winners=', '.join(d14.index[np.isclose(d14.accuracy,d14.accuracy.max())])
    delta=clean.loc[('D12-reduced',model),'accuracy']-clean.loc[('D12',model),'accuracy']
    change=stress.loc[('D14',model),'accuracy']-clean.loc[('D14',model),'accuracy']
    top=xai.loc['D14'].idxmax()
    doc=Document()
    doc.styles['Normal'].font.size=Pt(11)
    html=[]
    def title(t):
        doc.add_heading(t,0);html.append('<h1>'+escape(t)+'</h1>')
    def section(t,br=False):
        if br: doc.add_page_break()
        doc.add_heading(t,1);html.append(f'<h2 id="s{len(links)+1}">{escape(t)}</h2>');links.append(t)
    def para(t):
        doc.add_paragraph(t);html.append('<p>'+escape(t)+'</p>')
    def table(headers,rows):
        t=doc.add_table(rows=0,cols=len(headers));t.style='Light Shading Accent 1'
        arr=[headers]+list(rows)
        for row in arr:
            for cell,value in zip(t.add_row().cells,row):
                cell.text=str(value)
                for par in cell.paragraphs:
                    par.paragraph_format.space_after=Pt(2)
                    for run in par.runs: run.font.size=Pt(9)
        html.append('<div class="scroll"><table>'+''.join('<tr>'+''.join(f'<{tag}>{escape(str(z))}</{tag}>' for z in row)+'</tr>' for i,row in enumerate(arr) for tag in ['th' if i==0 else 'td'])+'</table></div>')
    def fig(fname,alt):
        path=OUT/fname
        plt.tight_layout();plt.savefig(path,dpi=160,bbox_inches='tight');plt.close()
        doc.add_picture(str(path),width=Inches(6))
        html.append('<img alt="'+escape(alt)+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">')
    links=[]
    title('Kidney disease prediction')
    para('Week 12 • Advanced experiments and explainability • Draft scientific report')
    section('1. Research question and design')
    para(f'Can fewer CKD measurements retain predictive accuracy, and how stable are kidney stone predictions when some urine measurements are unavailable? Reducing D12 from 24 to 13 inputs changed Extra Trees accuracy by {pp(delta)}. On D14, the highest mean clean accuracy among our three Week 12 alternatives was {pct(d14.accuracy.max())} ({winners}).')
    table(['Dataset view','Records','Predictors','Purpose'],[
        ['D12','400','24','Original CKD measurements'],['D12-reduced','400','13','Same rows, D13-aligned raw features'],
        ['D13','400','13','Supplied preprocessed CKD view'],['D14','90','6','Kidney stone classification']])
    para('Our contribution is a paired experiment on the same CKD records. We recreate the D13 feature list from raw D12, keep the original missing values and learn imputation within training folds. Comparing this view with full D12 isolates the effect of dropping features under our protocol. D13 gives a separate view of upstream preprocessing. All 400 labels and all observed entries of six audited numeric variables matched across D12 and D13 in Week 11.')
    para('Each dataset uses the Week 11 stratified five-fold splits repeated three times with seed 42. Each outer test fold stays unseen during model selection. On the remaining data, three-fold stratified grid search maximizes ROC-AUC. Numeric imputation and scaling, categorical imputation and one-hot encoding are fitted within each training split. The positive label is CKD or D14 target 1.')
    para('Extra Trees tests 100 trees with minimum leaf size 1 or 3 and either square-root or all features at each split. The L-BFGS MLP tests hidden layers (8) or (32,16) and regularization 0.01 or 1.0. Both use four candidate settings. The soft-voting ensemble averages the two tuned probabilities with equal weights. The classification threshold is 0.5.')
    section('2. Advanced ANN and ensemble comparison',True)
    table(['View','Method','Accuracy','F1','ROC-AUC','Brier¹'],
          [[ds,m,pct(r.accuracy),f'{r.f1:.3f}',f'{r.auc:.3f}',f'{r.brier:.3f}'] for (ds,m),r in clean.iterrows()])
    para('¹ Brier score is mean squared probability error. Lower values indicate more accurate probabilities. Accuracy counts correct class labels. F1 balances precision and recall. ROC-AUC measures ranking across possible decision thresholds.')
    cm=clean.accuracy.unstack().mul(100)
    cm.plot.bar(figsize=(7.2,3.0),rot=0,color=['#16675e','#e6a245','#42587d'])
    plt.ylabel('Mean accuracy (%)');plt.xlabel('');plt.ylim(0,110);plt.legend(loc='lower left',ncol=3,fontsize=8)
    fig('clean_accuracy.png','Mean accuracy of the tuned ensemble, MLP and soft vote for each kidney data view.')
    section('3. Paired comparison with Week 11',True)
    means=pairs.groupby(['view','baseline_model'])[['accuracy_11','accuracy_12','accuracy_delta','auc_delta']].mean()
    table(['View','Week 11 counterpart','Week 11 acc.','Week 12 acc.','Δ accuracy','Δ ROC-AUC'],
          [[ds,m,pct(r.accuracy_11),pct(r.accuracy_12),pp(r.accuracy_delta),pp(r.auc_delta)] for (ds,m),r in means.iterrows()])
    para('These comparisons use matching outer folds and fixed Week 11 counterparts. Tuning optimized ROC-AUC, so accuracy can decline even when ranking improves. Week 11 Extra Trees used 300 trees and the fixed MLP used up to 2,000 iterations. Week 12 uses 100 trees and an MLP limit of 1,000 iterations. A change in score cannot be attributed solely to tuning.')
    para(f'For D14, the tuned Extra Trees accuracy change was {pp(means.loc[("D14","Extra Trees"),"accuracy_delta"])} and the MLP change was {pp(means.loc[("D14","MLP (ANN)"),"accuracy_delta"])}. The Week 11 overall best was 82.59% (LightGBM and two-level stacking). The Week 12 best changed that headline score by {pp(d14.accuracy.max()-223/270)}. Model rankings here describe this sample.')
    section('4. Robustness and feature reduction',True)
    para('For each outer fold, we randomly mask 20% of test cells in expectation and predict again with the already-fitted training pipeline. All three models see the same mask in a fold. This simulates missing measurements at random. Real missingness can depend on patient condition and local laboratory practice.')
    table(['View','Method','Clean acc.','Masked acc.','Δ accuracy'],
          [[ds,m,pct(clean.loc[(ds,m),'accuracy']),pct(r.accuracy),pp(r.accuracy-clean.loc[(ds,m),'accuracy'])] for (ds,m),r in stress.iterrows()])
    para(f'On D14, masking changed Extra Trees accuracy by {pp(change)}. On D12, dropping 11 inputs changed clean accuracy by {pp(delta)} for Extra Trees. Comparing the reconstructed 13-feature view with the supplied D13 yields an additional difference of {pp(clean.loc[("D13",model),"accuracy"]-clean.loc[("D12-reduced",model),"accuracy"])} (D13 minus reconstructed). D13 also differs in coding and upstream imputation, so this second difference cannot identify a single cause.')
    section('5. Explainability on unseen records',True)
    para('We permuted one original test feature at a time, five times per outer fold, for the tuned Extra Trees estimator. The bars show the average drop in held-out ROC-AUC, in percentage points. A large drop means the fitted model relied on that measurement for ranking records. Correlated features can substitute for one another.')
    figx,axes=plt.subplots(1,2,figsize=(8,3.2))
    for ds,ax in zip(['D12','D14'],axes):
        a=xai.loc[ds].nlargest(5).sort_values()
        ax.barh(a.index,a.values,color='#167267');ax.set_title(ds);ax.set_xlabel('ROC-AUC drop (pp)')
    fig('xai.png','Leading permutation importances on full CKD and kidney stone data.')
    descriptions={'calc':'urinary calcium','gravity':'specific gravity','ph':'urine pH','osmo':'osmolality','cond':'conductivity','urea':'urea','hemo':'haemoglobin','sg':'specific gravity','sc':'serum creatinine','al':'albumin','pcv':'packed cell volume'}
    for ds in ['D12','D14']:
        first=xai.loc[ds].nlargest(2)
        detail=' and '.join(f'{descriptions.get(k,k)} ({k}, {v:.2f} pp)' for k,v in first.items())
        para(f'{ds}: the largest average ranking losses followed shuffling {detail}. These explain model predictions on these records. They do not establish biological causation.')
    section('6. Limitations and next experiment',True)
    para(f'D14 has 90 records and 18 observations per test fold. One wrong prediction changes a single fold’s accuracy by 5.56 percentage points. Repeated folds reuse records. These estimates establish internal validation; external clinical generalization remains untested. The D14 sorted index and D12 record ID were excluded throughout.')
    para(f'The MLP/Extra Trees searches logged {warnings} convergence warnings across candidate fits and refits. Grid choices were limited to four settings per family. The missingness experiment used one seeded mask per fold. Permutation scores are model-specific; only Extra Trees was explained. No independent CKD or stone cohort was available in the supplied files.')
    para('Next, evaluate the fixed candidate pipelines on an independent cohort, repeat the missingness stress test at several rates using multiple masks per fold, and run the Week 11 model settings inside the same search as explicit candidates. Compare feature reliance across model families before proposing a reduced measurement set.')
    para('Reference: Mahajan et al. (2024), A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets. Health and Technology 14, 597–613. DOI 10.1007/s12553-024-00835-w. Raw datasets correspond to references 37–39 (mansoordaku/ckdisease, abhia1999/chronic-kidney-disease, harshghadiya/kidneystone on Kaggle).')
    doc.save(ROOT/'Kidney_Week12_Draft.docx')
    notes=[('1 · Sou2el el recherche','Fi Week 11 jarrebna les modèles. Tawa se2elna: ken nna9sou les mesures mta3 CKD men 24 lـ13, 9addech yetbaddel el score 3la nafs les patients?'),
           ('2 · Kifeh 5tarna el modèles','Fil training jarrabna 4 réglages lel réseau de neurones w 4 lel Extra Trees. El test b9a 3la jnab. Ba3d jarrebna soft vote: na5dhou moyenne mta3 les deux probabilités.'),
           ('3 · Chneya tbaddel?',f'Fil tableau 3, n9aren nafs el modèle 3la nafs les splits. Fi D14, a7sen accuracy mta3 Week 12 {pct(d14.accuracy.max())}. Fil Week 11 a7sen score ken 82.59%.'),
           ('4 · Robustesse',f'Na77ina aléatoirement environ 20% mel mesures fil test w 3awedna prediction. Fi D14, Extra Trees t3adda men {pct(clean.loc[("D14",model),"accuracy"])} lـ{pct(stress.loc[("D14",model),"accuracy"])}.'),
           ('5 · XAI',f'Bech na3rfou 3lech el modèle ya3ti ses scores, n5alltou colonne wa7da bin les patients w n9issou 9addech yti7 el ROC-AUC. Fi D14 akther variable 3awwel 3liha Extra Trees hiya {top}.'),
           ('6 · Conclusion',f'Ki na99asna D12 lـ13 mesures, accuracy mta3 Extra Trees tbaddlet b {pp(delta)}. Bech na3rfou est-ce que résultat yet3awed 3la patients jدد, lezim cohorte indépendante.')]
    html.append('<details><summary>Validation walkthrough · btounsi</summary>'+''.join('<h3>'+escape(k)+'</h3><p>'+escape(v)+'</p>' for k,v in notes)+'</details>')
    nav='<nav>'+''.join(f'<a href="#s{i}">{escape(t)}</a>' for i,t in enumerate(links,1))+'</nav>'
    css='body{font:17px/1.6 system-ui;color:#233846;background:#f5f7f4;margin:0}main{max-width:900px;margin:auto;background:white;padding:4vw}h1{font-size:2.8em;line-height:1.1}h2{color:#176558;margin-top:2em}nav{display:flex;gap:10px;flex-wrap:wrap}a{color:#125e53}table{border-collapse:collapse;width:100%;font-size:0.9em}td,th{padding:7px 10px;text-align:left;border-bottom:1px solid #dae2de}th{background:#1e534e;color:white}tr:nth-child(even){background:#f1f5f2}img{max-width:100%;display:block;margin:1em auto}.scroll{overflow:auto}summary{cursor:pointer;font-weight:bold}details{margin:2em 0;padding:1em;background:#eaf2ee}'
    (ROOT/'Kidney_Week12_Results.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kidney experiments · Week 12</title><style>'+css+'</style><main>'+html[0]+nav+''.join(html[1:])+'</main></html>',encoding='utf-8')
if __name__=='__main__':
    main()
