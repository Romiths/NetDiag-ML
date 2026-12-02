"""Reproducible simulated training data, not measurements from real networks."""
from pathlib import Path
import json, csv, numpy as np, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
ROOT=Path(__file__).resolve().parent
FEATURES=['power','link','ip','gateway','dns','loss','latency']
LABELS=['normal','power','link','ip','gateway','dns','quality']
NAMES={'normal':'Сеть исправна','power':'Нет питания','link':'Нет физического соединения','ip':'Проблема IP / DHCP','gateway':'Недоступен шлюз','dns':'Ошибка DNS','quality':'Деградация качества связи'}
ADVICE={'normal':'Проверить конкретное приложение, если жалоба сохраняется.','power':'Проверить питание и блок питания оборудования.','link':'Проверить кабель, разъёмы, порт и индикатор Link.','ip':'Проверить DHCP, адрес и маску подсети.','gateway':'Проверить адрес шлюза, маршрутизацию и доступность маршрутизатора.','dns':'Проверить настройки DNS и разрешение имён.','quality':'Проверить нагрузку, ошибки интерфейсов, потери и задержку.'}
def generate(n=500, seed=42):
 rng=np.random.default_rng(seed); rows=[]; y=[]
 templates=[[1,1,1,1,1],[0,0,0,0,0],[1,0,0,0,0],[1,1,0,0,0],[1,1,1,0,0],[1,1,1,1,0],[1,1,1,1,1]]
 for label,base in zip(LABELS,templates):
  for _ in range(n):
   flags=np.array(base).copy(); flip=rng.random(5)<0.035; flags[flip]=1-flags[flip]
   if label=='quality': loss=float(np.clip(rng.normal(17,9),0,100)); lat=float(np.clip(rng.normal(210,90),0,2000))
   elif label in ['power','link','ip','gateway']: loss=100.; lat=0. # timeout; no measured RTT
   else: loss=float(np.clip(rng.normal(1,1.8),0,100)); lat=float(np.clip(rng.normal(30,18),0,2000))
   rows.append([*flags.tolist(),round(loss,2),round(lat,2)]); y.append(label)
 return np.array(rows),np.array(y)
def main():
 X,y=generate(); idx=np.arange(len(y)); tr,te=train_test_split(idx,test_size=.25,stratify=y,random_state=42)
 model=RandomForestClassifier(n_estimators=150,max_depth=8,min_samples_leaf=3,random_state=42,n_jobs=1).fit(X[tr],y[tr]); pred=model.predict(X[te]);
 (ROOT/'data').mkdir(exist_ok=True); (ROOT/'artifacts').mkdir(exist_ok=True)
 with (ROOT/'data/dataset.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(FEATURES+['label','split']); test=set(te);w.writerows([*row,label,'test' if i in test else 'train'] for i,(row,label) in enumerate(zip(X,y)))
 metrics={'total':len(y),'train':len(tr),'test':len(te),'accuracy':accuracy_score(y[te],pred),'macro_f1':f1_score(y[te],pred,average='macro'),'labels':LABELS,'confusion_matrix':confusion_matrix(y[te],pred,labels=LABELS).tolist(),'report':classification_report(y[te],pred,labels=LABELS,output_dict=True,zero_division=0),'importance':dict(zip(FEATURES,model.feature_importances_.tolist())),'seed':42,'data_source':'synthetic'}
 (ROOT/'artifacts/metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8');joblib.dump(model,ROOT/'artifacts/model.joblib');print(json.dumps({k:metrics[k] for k in ['total','train','test','accuracy','macro_f1']},indent=2))
if __name__=='__main__':main()
