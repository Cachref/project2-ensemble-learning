"""Nested validation, paired feature ablation, missing-value stress test and held-out XAI."""
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold, RepeatedStratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data import load
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
REDUCED = 'bp sg al su rbc bu sc sod pot hemo wc rc htn'.split()
SEED = 42

def data(view):
    X,y,_ = load('D12' if view=='D12-reduced' else view)
    return (X[REDUCED] if view=='D12-reduced' else X), y

def estimator(X, model):
    num = X.select_dtypes('number').columns.tolist()
    cat = X.columns.difference(num).tolist()
    pre = ColumnTransformer([
        ('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),num),
        ('category',make_pipeline(SimpleImputer(strategy='most_frequent'),
             OneHotEncoder(handle_unknown='ignore',drop='if_binary',sparse_output=False)),cat)])
    if model=='Extra Trees':
        clf=ExtraTreesClassifier(n_estimators=100,random_state=SEED)
        grid={'extratreesclassifier__min_samples_leaf':[1,3], 'extratreesclassifier__max_features':['sqrt',1.0]}
    else:
        clf=MLPClassifier(solver='lbfgs',max_iter=1000,random_state=SEED)
        grid={'mlpclassifier__hidden_layer_sizes':[(8,),(32,16)],'mlpclassifier__alpha':[.01,1.]}
    return make_pipeline(pre,clf),grid

def scores(y,p):
    labels=p>=.5
    return dict(accuracy=accuracy_score(y,labels),f1=f1_score(y,labels),recall=recall_score(y,labels),
                auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p))

def run(view,fold,tr,te):
    X,y=data(view)
    test=X.iloc[te].copy()
    # One shared mask for every model within this outer test fold.
    rng=np.random.default_rng(7300+fold)
    stressed=test.mask(rng.random(test.shape)<.20)
    outcomes=[]; explanations=[]; choices=[]; predictions=[]
    clean={}; masked={}
    for model in ['Extra Trees','MLP']:
        pipe,grid=estimator(X,model)
        cv=StratifiedKFold(3,shuffle=True,random_state=SEED+fold)
        search=GridSearchCV(pipe,grid,scoring='roc_auc',cv=cv,error_score='raise')
        with warnings.catch_warnings(record=True) as logs:
            warnings.simplefilter('always',ConvergenceWarning)
            search.fit(X.iloc[tr],y.iloc[tr])
        choices.append(dict(view=view,fold=fold,model=model,params=json.dumps(search.best_params_),
              inner_auc=search.best_score_,convergence_warnings=sum(issubclass(w.category,ConvergenceWarning) for w in logs)))
        clean[model]=search.predict_proba(test)[:,1]
        masked[model]=search.predict_proba(stressed)[:,1]
        if model=='Extra Trees':
            imp=permutation_importance(search.best_estimator_,test,y.iloc[te],scoring='roc_auc',n_repeats=5,random_state=100+fold)
            explanations.extend(dict(view=view,fold=fold,feature=k,auc_drop=v) for k,v in zip(test.columns,imp.importances_mean))
    for name,probs in [('clean',clean),('masked20',masked)]:
        probs['Soft vote']=(probs['Extra Trees']+probs['MLP'])/2
        for model,p in probs.items():
            outcomes.append(dict(view=view,fold=fold,condition=name,model=model,**scores(y.iloc[te],p)))
            predictions.extend(dict(view=view,fold=fold,condition=name,model=model,row=int(i),label=int(label),probability=q)
                               for i,label,q in zip(te,y.iloc[te],p))
    return outcomes,explanations,choices,predictions

def main():
    tasks=[]
    for view in ['D12','D12-reduced','D13','D14']:
        X,y=data(view)
        cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=SEED)
        tasks.extend(delayed(run)(view,k,tr,te) for k,(tr,te) in enumerate(cv.split(X,y)))
    batches=Parallel(n_jobs=4)(tasks)
    OUT.mkdir(exist_ok=True)
    for i,name in enumerate(['folds','xai','tuning','predictions']):
        pd.DataFrame(row for b in batches for row in b[i]).to_csv(OUT/(name+'.csv'),index=False)
    f=pd.read_csv(OUT/'folds.csv')
    assert len(f)==360 and not f.isna().any().any()
    f.groupby(['view','condition','model']).mean(numeric_only=True).drop(columns='fold').to_csv(OUT/'summary.csv')
    base=pd.read_csv(ROOT/'week11_reference.csv')
    cur=f.query("condition=='clean' and view!='D12-reduced' and model!='Soft vote'").copy()
    cur['baseline_model']=cur.model.replace({'MLP':'MLP (ANN)'})
    paired=cur.merge(base,left_on=['view','fold','baseline_model'],right_on=['dataset','fold','model'],validate='one_to_one',suffixes=('_12','_11'))
    assert len(paired)==90
    for metric in ['accuracy','auc','f1']:
        paired[metric+'_delta']=paired[metric+'_12']-paired[metric+'_11']
    paired.to_csv(OUT/'paired_week11.csv',index=False)

if __name__=='__main__':
    main()
