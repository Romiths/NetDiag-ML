import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from fastapi.testclient import TestClient
import app as service
@pytest.fixture
def client(tmp_path,monkeypatch):
 monkeypatch.setattr(service,'DB',tmp_path/'test.sqlite');return TestClient(service.app)
CASES=[('normal',[1,1,1,1,1,0,25]),('power',[0,0,0,0,0,100,0]),('link',[1,0,0,0,0,100,0]),('ip',[1,1,0,0,0,100,0]),('gateway',[1,1,1,0,0,100,0]),('dns',[1,1,1,1,0,0,25]),('quality',[1,1,1,1,1,25,220])]
@pytest.mark.parametrize('label,values',CASES)
def test_predict(client,label,values):
 r=client.post('/api/predict',json=dict(zip(service.FEATURES,values)));assert r.status_code==200; d=r.json();assert d['label']==label;assert abs(sum(d['probabilities'].values())-1)<1e-8;assert client.get('/api/history').json()[0]['label']==label
@pytest.mark.parametrize('key,value',[('loss',101),('latency',-1),('power',2)])
def test_invalid(client,key,value):
 d=dict(zip(service.FEATURES,CASES[0][1]));d[key]=value;assert client.post('/api/predict',json=d).status_code==422;assert client.get('/api/history').json()==[]
def test_routes(client):
 assert client.get('/').status_code==200;assert client.get('/health').json()['status']=='ok';assert client.get('/api/metrics').json()['test']==875;assert client.get('/api/history?limit=0').status_code==422
