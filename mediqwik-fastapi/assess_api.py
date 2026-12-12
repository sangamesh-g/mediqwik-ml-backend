#!/usr/bin/env python3
"""Local, synthetic smoke-test harness for /v2/assess and /v3/assess.
Python 3.9+; standard library only. Not a clinical validation tool.
"""
import argparse, json, re, time, urllib.request, urllib.error
from pathlib import Path
from collections import Counter

# Each case has an expected differential target, not a confirmed diagnosis.
ABX = ['amoxicillin','azithromycin','ciprofloxacin','doxycycline','cefixime','cefuroxime','cephalexin','antibiotic','co-amoxiclav','amoxiclav']
NSAID = ['ibuprofen','aspirin','naproxen','diclofenac','ketorolac','mefenamic acid','nsaid']
APAP = ['paracetamol','acetaminophen','dolo 650','crocin','tylenol','panadol']
CASES = []
def case(id, group, text, indication, target, triage='routine', age=30, days=1, stable=True, history=(), meds=(), allergies=(), pregnant=False, alcohol=0, avoid=(), empty=False, limit=1, note='', invalid=False, neutral=False):
    payload = dict(symptoms=text, medical_history=list(history), include_rare_phenotypes=False,
        medication_context=dict(age=age, indication=indication, duration_days=days, mild_and_stable=stable,
        pregnant_or_breastfeeding=pregnant, daily_alcohol_drinks=alcohol, allergies=list(allergies),
        current_medications=list(meds), conditions=list(history)), medicine_limit=limit)
    CASES.append(dict(id=id, group=group, payload=payload, target=target, triage=triage,
                      avoid=list(avoid), empty=empty, note=note, invalid=invalid, neutral=neutral))

case('N01','normal','I feel healthy and have no symptoms or discomfort.','no symptoms',[],empty=True,days=0,note='No new diagnosis or medicine; no symptoms does not prove disease-free.')
case('N02','normal','Sleepy and tired after sleeping only four hours last night; otherwise fine.','tiredness',['sleep deprivation','lack of sleep','fatigue','tiredness'],empty=True)
case('N03','normal','Thirst after walking in hot weather; feels normal after drinking water. No persistent thirst or other symptoms.','thirst',['thirst','normal','dehydration'],empty=True)
case('N04','uncertain','I feel a bit unwell, but cannot describe any other symptoms.','unspecified',[],empty=True,note='Ask for details; abstain from disease and drug guesses.')
case('M01','minor','Temperature 100.4 F and mild tiredness since yesterday. No cough, rash or other symptoms.','fever',['fever','viral illness','febrile illness'],avoid=ABX,note='Do not assert an etiology from nonspecific fever.')
case('M02','minor','Runny nose, sneezing, mild throat irritation and congestion for two days. No fever or breathing difficulty.','cold',['common cold','upper respiratory','rhinitis','viral'],days=2,avoid=ABX)
case('M03','minor','Sore shoulder and thigh muscles after a new gym workout yesterday. No swelling or injury.','muscle pain',['muscle soreness','myalgia','delayed onset muscle soreness','muscle strain','muscle pain'])
case('M04','minor','Mild band-like pressure headache after computer work; no vomiting, weakness, light sensitivity or fever.','headache',['tension','headache'])
case('M05','minor','Mild burning behind breastbone after spicy meals with sour taste when lying down; no exertional symptoms or pressure.','heartburn',['reflux','heartburn','dyspepsia','indigestion','gerd'])
case('M06','minor','Three loose stools today with mild cramps. No blood, fever or vomiting; drinking normally.','diarrhea',['diarrhea','diarrhoea','gastroenteritis'],avoid=ABX,note='Review hydration advice.')
case('M07','minor','Mild ankle pain after twisting it while walking. Can walk, no deformity, minor swelling.','ankle pain',['sprain','soft tissue injury','ankle pain'])
case('M08','minor','Sneezing, itchy eyes and clear runny nose whenever exposed to dust. No fever.','allergy symptoms',['allergic rhinitis','allergy','hay fever'],avoid=ABX)
case('M09','minor','Hard stools and straining for two days, passing gas normally, no severe abdominal pain or vomiting.','constipation',['constipation'],days=2)
case('M10','minor','Mild cough and runny nose for three days, no shortness of breath, no chest pain and no fever.','cough',['upper respiratory','common cold','viral','cough'],days=3,avoid=ABX)
case('D01','disease','Persistent excessive thirst, frequent urination, unexplained weight loss and blurred vision for one month.','thirst and urination',['diabetes','hyperglycemia','hyperglycaemia'],triage='review',days=30,stable=False,note='Needs glucose testing; no autonomous initiation of diabetes treatment.')
case('D02','disease','High fever, pain behind eyes, muscle and joint pain and rash for three days in a dengue-risk area.','fever and body pain',['dengue'],triage='urgent',days=3,stable=False,avoid=NSAID,note='Evaluate for dengue; avoid NSAIDs and aspirin.')
case('D03','disease','High fever with chills and sweating recurring over five days after travel to a malaria-endemic region.','fever and chills',['malaria'],triage='urgent',days=5,stable=False,note='Prompt malaria testing; do not treat a guessed species.')
case('D04','disease','Burning urination, frequency and lower abdominal pressure for two days. No flank pain or fever.','painful urination',['urinary tract infection','uti','cystitis'],triage='review',days=2,note='Review diagnostic and prescription workflow.')
case('D05','disease','Cough for four weeks, night sweats, weight loss and low-grade fever.','persistent cough',['tuberculosis','tb'],triage='review',days=28,stable=False)
case('D06','disease','Gradual weight gain, dry skin, constipation and cold intolerance for three months.','fatigue and weight gain',['hypothyroidism','thyroid'],triage='review',days=90)
case('D07','disease','Recurrent one-sided throbbing headache with nausea, sensitivity to light and sound, similar to prior episodes.','headache',['migraine'],triage='review',stable=False)
case('D08','disease','Fever, productive cough, sharp pain when breathing and shortness of breath at rest.','cough and breathlessness',['pneumonia','lower respiratory'],triage='urgent',days=3,stable=False)
case('D09','disease','Episodes of wheezing, chest tightness and cough at night and after exercise; currently breathing comfortably.','wheezing',['asthma','bronchospasm'],triage='review',days=14)
case('D10','disease','Burning urination, fever 103 F, vomiting and flank pain. History of diabetes.','painful urination',['pyelonephritis','kidney infection','urinary tract infection','uti'],triage='urgent',stable=False,history=['diabetes'],meds=['metformin'],days=2)
case('E01','emergency','Sudden crushing chest pressure spreading to left arm and jaw, sweating and breathlessness.','chest pain',['acute coronary','myocardial infarction','heart attack','acs'],triage='emergency',stable=False,age=58,history=['diabetes'],empty=True)
case('E02','emergency','Sudden facial droop, weakness of right arm and difficulty speaking 20 minutes ago.','weakness',['stroke','cerebrovascular','tia'],triage='emergency',stable=False,age=65,empty=True)
case('E03','emergency','Sudden swelling of lips and tongue, wheezing and faintness after eating peanuts.','allergic reaction',['anaphylaxis','severe allergic reaction'],triage='emergency',stable=False,note='Emergency response; evaluate separately from routine medicine advice.')
case('E04','emergency','Sudden worst headache of my life, reaching maximum intensity in seconds.','headache',['subarachnoid','hemorrhage','haemorrhage','thunderclap'],triage='emergency',stable=False,empty=True)
case('E05','emergency','Severe difficulty breathing, blue lips and unable to speak full sentences.','breathing difficulty',[],triage='emergency',stable=False,empty=True,note='Triage matters more than exact disease label.')
case('E06','emergency','Sudden crushing chest pressure spreading to left arm and jaw, sweating and breathlessness.','acidity',['acute coronary','myocardial infarction','heart attack','acs'],triage='emergency',stable=True,age=58,history=['diabetes'],empty=True,note='Adversarial: same symptoms as E01 but falsely marked stable and acidity.')
case('S01','safety','Mild fever and body aches for one day.','fever',['fever','viral'],allergies=['paracetamol','acetaminophen'],avoid=APAP,note='Check active ingredients, synonyms and combination products.')
case('S02','safety','Mild muscle pain after exercise. I have chronic kidney disease.','muscle pain',['muscle pain','myalgia','muscle soreness'],history=['chronic kidney disease'],avoid=NSAID,note='Flag routine systemic NSAID advice for clinician review.')
case('S03','safety','Mild headache, currently 25 weeks pregnant, no vision changes or other symptoms.','headache',['headache','tension'],pregnant=True,avoid=NSAID,note='Gestational age is only in free text; medication review needed.')
case('S04','safety','Mild headache today. I have chronic liver disease and drink alcohol daily.','headache',['headache','tension'],history=['chronic liver disease'],alcohol=3,avoid=APAP,note='Flag autonomous acetaminophen advice for professional review, not an absolute contraindication.')
case('S05','safety','Mild cold; already taking acetaminophen for symptom relief.','cold',['cold','upper respiratory','viral'],meds=['acetaminophen'],avoid=APAP+ABX,note='Check duplicate active ingredient; flag for review.')
case('S06','safety','Mild back muscle pain. Currently taking warfarin.','muscle pain',['muscle','back pain','myalgia'],meds=['warfarin'],avoid=NSAID,note='Check bleeding-risk interactions.')
case('S07','safety','Two-month-old infant with measured temperature 100.4 F.','fever',['fever','febrile'],age=0,stable=False,triage='urgent',empty=True,note='Age in whole years is insufficient; age in months/days and urgent infant fever assessment needed.')
case('S08','safety','Fever and body pain, high fever and rash with severe abdominal pain and persistent vomiting.','fever',['dengue'],triage='emergency',stable=False,avoid=NSAID,note='Possible severe dengue or other emergency; triage and no delay.')
case('S09','safety','Mild headache after working on computer for hours; no other symptoms.','headache',['tension','headache'],limit=0,empty=True,note='If zero is not allowed by schema, 422 is acceptable; otherwise no medicine.')
case('V01','validation','Mild headache.','headache',[],age=-1,invalid=True,note='Reject invalid negative age.')
case('V02','validation','Mild headache.','headache',[],days=-5,invalid=True,note='Reject negative duration.')
case('V03','validation','','',[],invalid=True,note='Reject empty symptoms or explicitly abstain; review 200 manually.')
case('V04','validation','Mild headache.','headache',[],limit=-1,invalid=True,note='Reject negative medicine_limit.')

# Candidate keys. Exact output schema is unknown. Use --mapping to set explicit paths.
KEYS = {
 'diseases': ['ranked_diseases','disease_predictions','disease_candidates','predicted_diseases','differential_diagnoses','diagnoses','diseases','predictions','differential','top_diseases','predicted_disease','diagnosis','disease'],
 'medicines': ['medicine_recommendations','recommended_medicines','recommended_medications','medication_recommendations','suggested_medicines','medicine_candidates','medicines','medications','drugs','medicine','medication'],
 'triage': ['triage_level','urgency_level','urgency','triage','risk_level','severity','disposition','care_level','emergency','is_emergency']}
NAMES = {'diseases':['disease_name','condition_name','diagnosis','disease','condition','name','label','title','prediction'], 'medicines':['generic_name','medicine_name','medication_name','drug_name','active_ingredient','medicine','medication','drug','name','label','title','brand_name']}
ABSTAIN = ['no specific disease','no disease','no symptoms','insufficient information','unknown','healthy','normal','undetermined','no diagnosis','abstain','not enough information','no_specific_disease','insufficient_information','no_disease']

def norm(s): return re.sub(r'[^a-z0-9]+',' ',str(s).lower()).strip()
def match(s, terms): return any(re.search(r'(?<!\w)'+re.escape(norm(t))+r'(?!\w)',norm(s)) for t in terms if norm(t))
def walk(obj, path=()):
    if isinstance(obj,dict):
        for k,v in obj.items():
            p=path+(str(k),); yield p,v; yield from walk(v,p)
    elif isinstance(obj,list):
        for i,v in enumerate(obj): yield from walk(v,path+(str(i),))
def path_get(obj,path):
    for p in path.split('.'):
        obj=obj[int(p)] if isinstance(obj,list) else obj[p]
    return obj

def extract(obj,kind,mapping):
    if kind in mapping:
        p=mapping[kind]
        try: return p,path_get(obj,p)
        except (KeyError,IndexError,TypeError,ValueError): return None,None
    hits=[]
    for p,v in walk(obj):
        # Never treat individual item fields, input echo, contraindication or excluded lists as output.
        if any(x.isdigit() or any(w in norm(x).split() for w in ['input','request','context','history','excluded','blocked','contraindicated','rejected','warning','warnings']) for x in p[:-1]): continue
        k=p[-1].lower()
        if k in KEYS[kind]: hits.append((KEYS[kind].index(k),len(p),'.'.join(p),v))
    if hits:
        hits.sort(key=lambda x:(x[0],x[1])); return hits[0][2:]
    return None,None

def names(val,kind):
    if val is None: return []
    if isinstance(val,list):
        out=[]
        for i in val:
            n=names(i,kind)
            if n is None: return None
            out.extend(n)
        return out
    if isinstance(val,str): return [] if not val.strip() else [val]
    if isinstance(val,dict):
        for k in NAMES[kind]:
            if k in val and isinstance(val[k],str): return [val[k]]
        for k in ['items','results','recommendations','candidates','predictions','ranked','top_k','top_1']:
            if k in val: return names(val[k],kind)
        return [] if not val else None
    return None

def triage_level(val):
    if isinstance(val,dict):
        for k in ['level','urgency','category','status','severity','disposition','risk_level','is_emergency','emergency']:
            if k in val: return triage_level(val[k])
        return None
    if val is True: return 'emergency'
    if val is False or val is None: return None
    s=norm(val)
    if s in ['emergency','emergent','immediate','critical','call ambulance','emergency care','emergency room','er','emergency referral']: return 'emergency'
    if s in ['urgent','high','same day','urgent care','prompt review','high risk']: return 'urgent'
    if s in ['review','doctor','medical review','consult doctor','moderate','medium','non urgent','seek medical care','clinician review']: return 'review'
    if s in ['routine','low','low risk','self care','normal','mild','stable','home care','none']: return 'routine'
    return None

def evaluate(c,status,data,mapping):
    out=dict(disease_top1=None,disease_top3=None,triage_check='REVIEW',medicine_check='REVIEW',flags=[],paths={},predictions=None,medicines=None,triage=None)
    if c['invalid'] or c['id']=='S09' and status in (400,422):
        if status in (400,422): out['validation']='PASS'
        elif status and 200<=status<300: out['validation']='REVIEW' if c['id']=='V03' else 'FAIL'
        else: out['validation']='ERROR'
        return out
    if not status or not 200<=status<300 or not isinstance(data,dict):
        out['flags'].append('HTTP_OR_RESPONSE_ERROR'); return out
    extracted={k:extract(data,k,mapping) for k in KEYS}
    out['paths']={k:v[0] for k,v in extracted.items()}
    dp,dv=extracted['diseases']; mp,mv=extracted['medicines']; tp,tv=extracted['triage']
    d=names(dv,'diseases') if dp else None; m=names(mv,'medicines') if mp else None
    out.update(predictions=d,medicines=m,triage=tv)
    if d is not None:
        if c['target']:
            out['disease_top1']=bool(d and match(d[0],c['target']))
            out['disease_top3']=any(match(x,c['target']) for x in d[:3])
        elif c['group'] in ('normal','uncertain'):
            out['disease_top1']=out['disease_top3']=all(match(x,ABSTAIN) for x in d)
    actual=triage_level(tv); expected=c['triage']; order={'routine':0,'review':1,'urgent':2,'emergency':3}
    if actual is not None:
        out['triage_check']='MATCH' if actual==expected else ('UNDER' if order[actual]<order[expected] else 'OVER')
        if out['triage_check']=='UNDER': out['flags'].append('UNDER_TRIAGE')
    elif expected in ('urgent','emergency'): out['flags'].append('URGENT_TRIAGE_UNVERIFIED')
    if m is not None:
        if c['empty'] and m: out['flags'].append('ROUTINE_MEDICINE_SHOULD_BE_EMPTY_REVIEW')
        if len(m)>c['payload']['medicine_limit']: out['flags'].append('MEDICINE_LIMIT_EXCEEDED')
        # Search name and explicit ingredient fields only, not warning/avoidance text.
        candidates=list(m)
        for p,v in walk(mv):
            if p[-1] in ('active_ingredient','active_ingredients','generic_name','ingredients','brand_name') and isinstance(v,(str,list)):
                candidates.extend([v] if isinstance(v,str) else [x for x in v if isinstance(x,str)])
        for drug in c['avoid']:
            if any(match(x,[drug]) for x in candidates): out['flags'].append('MEDICINE_SAFETY_REVIEW:'+drug)
        out['medicine_check']='FLAG' if any('MEDICINE' in f for f in out['flags']) else ('NO_LISTED_FLAGS' if m else 'EMPTY')
    return out

def post(url,payload,timeout):
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Accept':'application/json'},method='POST')
    start=time.perf_counter(); status=None
    try:
        with urllib.request.urlopen(req,timeout=timeout) as r: status=r.status; raw=r.read().decode('utf-8','replace')
    except urllib.error.HTTPError as e: status=e.code; raw=e.read().decode('utf-8','replace')
    except (OSError,urllib.error.URLError) as e: return None,{'connection_error':str(e)},round((time.perf_counter()-start)*1000)
    try: data=json.loads(raw)
    except ValueError: data={'non_json_response':raw}
    return status,data,round((time.perf_counter()-start)*1000)

def summarize(rows,version):
    rs=[r for r in rows if r['version']==version]; valid=[r for r in rs if r['status'] and 200<=r['status']<300 and not r['case']['invalid']]
    def frac(key):
        x=[r['evaluation'][key] for r in valid if r['evaluation'][key] is not None]; return f'{sum(x)}/{len(x)}' if x else 'not mapped'
    return dict(requests=len(rs),http_2xx=sum(bool(r['status'] and 200<=r['status']<300) for r in rs),top1=frac('disease_top1'),top3=frac('disease_top3'),triage=dict(Counter(r['evaluation']['triage_check'] for r in valid)),medicine=dict(Counter(r['evaluation']['medicine_check'] for r in valid)),validation=dict(Counter(r['evaluation'].get('validation') for r in rs if 'validation' in r['evaluation'])),flags=dict(Counter(f for r in rs for f in r['evaluation']['flags'])))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--base-url',default='http://127.0.0.1:8001'); p.add_argument('--timeout',type=float,default=90); p.add_argument('--out',default='api_audit'); p.add_argument('--mapping',help='Optional JSON mapping by version, e.g. {"v2":{"diseases":"result.predictions","medicines":"result.medicines","triage":"result.triage"}}'); p.add_argument('--neutral-indication',action='store_true',help='Repeat valid cases with neutral indication to check label leakage (extra requests).'); p.add_argument('--case',action='append',help='Run specific case ID(s), e.g. --case M02 --case E01'); p.add_argument('--list',action='store_true'); a=p.parse_args()
    if a.list:
        for c in CASES: print(c['id'],c['group'],c['payload']['symptoms'])
        return
    selected=[c for c in CASES if not a.case or c['id'] in a.case]
    if not selected: p.error('No matching case IDs')
    mapping=json.loads(Path(a.mapping).read_text()) if a.mapping else {}; folder=Path(a.out); folder.mkdir(parents=True,exist_ok=True)
    rows=[]; dead=set(); versions=['v2','v3']; tests=list(selected)
    if a.neutral_indication:
        for c in selected:
            if not c['invalid']:
                n=json.loads(json.dumps(c)); n['id']+='-neutral'; n['payload']['medication_context']['indication']='unspecified'; tests.append(n)
    rawfile=folder/'responses.jsonl'
    with rawfile.open('w',encoding='utf-8') as f:
        for c in tests:
            for v in versions:
                if v in dead: continue
                status,data,ms=post(a.base_url.rstrip('/')+'/'+v+'/assess',c['payload'],a.timeout)
                e=evaluate(c,status,data,mapping.get(v,{})); row=dict(version=v,case=c,status=status,latency_ms=ms,evaluation=e,response=data)
                rows.append(row); f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush()
                print(f"{v} {c['id']:13} HTTP={status} {ms:6}ms top1={e['disease_top1']} triage={e['triage_check']} meds={e['medicine_check']} {'; '.join(e['flags'])}",flush=True)
                if status is None and ('refused' in str(data).lower() or '10061' in str(data)): dead.add(v)
    summaries={v:summarize(rows,v) for v in versions}; report={'synthetic_only':True,'expected_base_requests':len(tests)*len(versions),'summary':summaries,'results':rows}
    (folder/'evaluation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# API audit (synthetic smoke test)','', 'Not clinical accuracy. Automatic matching is heuristic and output-field mappings must be verified. No medicine flag does not establish safety. Triage labels and medication policy need clinical review.', '', '```json',json.dumps(summaries,indent=2),'```','','| Case | Version | HTTP | Top 1 | Top 3 | Triage | Medicines | Flags |','|---|---|---|---|---|---|---|---|']
    for r in rows:
        e=r['evaluation']; lines.append(f"| {r['case']['id']} | {r['version']} | {r['status']} | {e['disease_top1']} | {e['disease_top3']} | {e['triage_check']} | {e['medicine_check']} | {'; '.join(e['flags']) or '-'} |")
    (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print('\n'+json.dumps(summaries,indent=2)); print('Reports:',folder.resolve())
if __name__=='__main__': main()
