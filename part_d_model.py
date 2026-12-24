"""Train leakage-free models and choose an outreach threshold by net value."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUT=Path("outputs")
SEED=42
NUMERIC=["tenure_months","monthly_charges_inr","support_calls_30d","autopay","tickets_90d",
         "avg_resolution_hours","high_priority_tickets","usage_change_pct","usage_3m_avg_gb"]
CANDIDATES=NUMERIC+["line","contract"]


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),model)


def lr(**kwargs):
    return LogisticRegression(max_iter=1000,random_state=SEED,**kwargs)


def dump(name,contents):
    (OUT/name).write_text(json.dumps(contents,indent=2)+"\n")


def run():
    df=pd.read_csv(OUT/"subscriber_features.csv")
    df[["tickets_90d","high_priority_tickets"]]=df[["tickets_90d","high_priority_tickets"]].fillna(0)
    X=pd.get_dummies(df[CANDIDATES],columns=["line","contract"],drop_first=True).astype(float)
    y=df.churned
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=SEED,stratify=y)
    baseline=dict(train_rows=len(ytr),test_rows=len(yte),train_churners=int(ytr.sum()),test_churners=int(yte.sum()),
                  lazy_accuracy=float(1-yte.mean()),lazy_recall=0)
    scan=df[NUMERIC+["retention_offer_declined"]].copy()
    scan["cancellation_reason"]=df.cancellation_reason.fillna("").ne("").astype(int)
    scan["avg_resolution_hours"]=scan.avg_resolution_hours.fillna(scan.avg_resolution_hours.median())
    scan_rows=[]
    for col in scan:
        auc=roc_auc_score(y,scan[col]); auc=max(auc,1-auc)
        scan_rows.append((col,auc,auc>=.90))
    pd.DataFrame(scan_rows,columns=["feature","single_feature_auc","flagged"]).to_csv(OUT/"leakage_scan.csv",index=False)
    comparison=[]
    clean_model=pipeline(lr()).fit(Xtr,ytr)
    leaked=X.assign(retention_offer_declined=scan.retention_offer_declined,cancellation_reason=scan.cancellation_reason)
    for name,train,test in [("clean",Xtr,Xte),("with_leaks",leaked.loc[Xtr.index],leaked.loc[Xte.index])]:
        model=clean_model if name=="clean" else pipeline(lr()).fit(train,ytr)
        coeff=np.sort(np.abs(model[-1].coef_[0]))
        comparison.append((name,roc_auc_score(yte,model.predict_proba(test)[:,1]),coeff[-1],np.median(coeff[:-1])))
    pd.DataFrame(comparison,columns=["variant","test_auc","largest_abs_coefficient","median_abs_other_coefficients"]).to_csv(OUT/"leakage_model_comparison.csv",index=False)
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
    models={"lr":lr(),**{f"knn_k{k}":KNeighborsClassifier(n_neighbors=k,p=2) for k in [3,5,7,9,11]},
            "knn_k7_manhattan":KNeighborsClassifier(n_neighbors=7,p=1),
            "dt_entropy":DecisionTreeClassifier(criterion="entropy",random_state=SEED),
            "dt_gini":DecisionTreeClassifier(criterion="gini",random_state=SEED),
            "dt_entropy_d4":DecisionTreeClassifier(criterion="entropy",max_depth=4,random_state=SEED),
            **{f"rf_{n}":RandomForestClassifier(n_estimators=n,random_state=SEED) for n in [10,20,50,100]},
            **{f"gb_lr{rate}":GradientBoostingClassifier(learning_rate=rate,max_depth=3,n_estimators=100,random_state=SEED)
               for rate in [.1,.5]}}
    rows=[]
    for name,model in models.items():
        s=cross_validate(pipeline(model),Xtr,ytr,cv=cv,scoring=["f1","roc_auc","accuracy"],return_train_score=True)
        f,fs=s["test_f1"].mean(),s["test_f1"].std(ddof=1)
        a,as_=s["test_roc_auc"].mean(),s["test_roc_auc"].std(ddof=1)
        rows.append((name,f,fs,a,as_,a-2*as_,a+2*as_,s["test_accuracy"].mean(),s["train_accuracy"].mean(),s["fit_time"].mean()))
        print("Evaluated",name,flush=True)
    pd.DataFrame(rows,columns=["model","cv_f1_mean","cv_f1_std","cv_auc_mean","cv_auc_std","cv_auc_low","cv_auc_high",
                               "cv_accuracy_mean","train_accuracy_mean","fit_seconds_mean"]).to_csv(OUT/"model_comparison.csv",index=False)
    scaled_train=clean_model[:-1].transform(Xtr); scaled_test=clean_model[:-1].transform(Xte)
    sm_X,sm_y=SMOTE(random_state=SEED).fit_resample(scaled_train,ytr)
    baseline.update(smote_train_rows=len(sm_y),smote_train_churners=int(sm_y.sum()))
    dump("split_and_baseline.json",baseline)
    imbalance=[]
    for name,model in [("none",clean_model[-1]),("class_weight_balanced",lr(class_weight="balanced").fit(scaled_train,ytr)),
                        ("smote",lr().fit(sm_X,sm_y))]:
        pred=model.predict(scaled_test); prob=model.predict_proba(scaled_test)[:,1]
        imbalance.append((name,accuracy_score(yte,pred),precision_score(yte,pred,zero_division=0),
                          recall_score(yte,pred),f1_score(yte,pred),roc_auc_score(yte,prob)))
    pd.DataFrame(imbalance,columns=["strategy","accuracy","precision","recall","f1","roc_auc"]).to_csv(OUT/"imbalance_comparison.csv",index=False)
    prob=clean_model.predict_proba(Xte)[:,1]
    thresholds=[]
    for threshold in [i/100 for i in range(10,71,5)]:
        pred=prob>=threshold; tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
        thresholds.append((threshold,tp,fp,fn,precision_score(yte,pred,zero_division=0),recall_score(yte,pred),
                           f1_score(yte,pred),tp*.35*4800-(tp+fp)*500))
    table=pd.DataFrame(thresholds,columns=["threshold","tp","fp","fn","precision","recall","f1","net_value_inr"])
    table.to_csv(OUT/"threshold_table.csv",index=False)
    best=table.loc[table.net_value_inr.idxmax()]; fbest=table.loc[table.f1.idxmax()]; T=float(best.threshold)
    dump("chosen_threshold.json",dict(threshold=T,net_value_inr=float(best.net_value_inr),
         f1_optimal_threshold=float(fbest.threshold),net_value_at_f1_optimal_inr=float(fbest.net_value_inr)))
    pd.DataFrame({"feature":X.columns,"coefficient":clean_model[-1].coef_[0]}).to_csv(OUT/"lr_coefficients.csv",index=False)
    oof=cross_val_predict(pipeline(lr()),X,y,cv=cv,method="predict_proba")[:,1]
    risk=np.select([oof>=T,oof>=T/2],["High","Medium"],default="Low")
    scores=pd.DataFrame({"subscriber_id":df.subscriber_id,"churn_probability":oof.round(4),"risk_band":risk})
    scores.to_csv(OUT/"churn_scores.csv",index=False)
    dump("churn_scores_summary.json",dict(oof_roc_auc=roc_auc_score(y,oof),threshold=T,
         rows_per_band=scores.risk_band.value_counts().to_dict(),churn_rate_per_band=df.assign(risk_band=risk).groupby("risk_band").churned.mean().to_dict()))


if __name__=="__main__":
    run()
