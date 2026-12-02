from pathlib import Path
from datetime import datetime, timezone
import os, json, sqlite3, joblib
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from train import ROOT, FEATURES, NAMES, ADVICE
DB=Path(os.environ.get('DB_PATH',str(ROOT/'data/history.sqlite')))
app=FastAPI(title='NetDiag ML',version='1.0.0')
model=joblib.load(ROOT/'artifacts/model.joblib')
class Measurements(BaseModel):
 power: int=Field(ge=0,le=1); link: int=Field(ge=0,le=1); ip: int=Field(ge=0,le=1); gateway: int=Field(ge=0,le=1); dns: int=Field(ge=0,le=1)
 loss: float=Field(ge=0,le=100); latency: float=Field(ge=0,le=2000)
def connect():
 DB.parent.mkdir(parents=True,exist_ok=True); c=sqlite3.connect(DB);c.execute('CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, input TEXT NOT NULL, label TEXT NOT NULL, confidence REAL NOT NULL)');return c
@app.get('/')
def index():return FileResponse(ROOT/'static/index.html')
@app.get('/health')
def health():return {'status':'ok','model':'random_forest'}
@app.get('/api/metrics')
def metrics():return json.loads((ROOT/'artifacts/metrics.json').read_text(encoding='utf-8'))
@app.post('/api/predict')
def predict(m: Measurements):
 data=m.model_dump();x=[[data[k] for k in FEATURES]];p=model.predict_proba(x)[0]; i=int(p.argmax()); label=str(model.classes_[i]);confidence=float(p[i]);now=datetime.now(timezone.utc).isoformat();
 with connect() as c:c.execute('INSERT INTO history(created_at,input,label,confidence) VALUES(?,?,?,?)',(now,json.dumps(data),label,confidence))
 return {'label':label,'diagnosis':NAMES[label],'confidence':confidence,'advice':ADVICE[label],'warning':'Низкая уверенность: требуется ручная проверка.' if confidence<.65 else 'Предварительный результат; подтвердите измерениями.','probabilities':{NAMES[str(k)]:float(v) for k,v in zip(model.classes_,p)}}
@app.get('/api/history')
def history(limit:int=Query(20,ge=1,le=100)):
 with connect() as c: rows=c.execute('SELECT id,created_at,input,label,confidence FROM history ORDER BY id DESC LIMIT ?',(limit,)).fetchall()
 return [{'id':r[0],'created_at':r[1],'input':json.loads(r[2]),'label':r[3],'diagnosis':NAMES[r[3]],'confidence':r[4]} for r in rows]
