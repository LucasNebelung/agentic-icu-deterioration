"""Synthetic-only review fixture; also serves the UI for browser checks."""
import argparse
import json
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from label_review_gui import Console, Handler


def make_run(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dictionary = {
        'hr':'Heart rate', 'map':'Mean arterial pressure (arterial)',
        'lactate':'Lactate (Blood)', 'spo2':'Oxygen saturation', 'fio2':'FiO2',
        'peep':'PEEP', 'cr':'Creatinine (Blood)', 'k':'Potassium (Blood)',
        'ph':'pH (Blood)', 'motor':'GCS motor response', 'verbal':'GCS verbal response',
        'sed':'Riker-SAS Scale', 'drug':'IN Norepinephrine',
    }
    bases = {'hr':88,'map':76,'lactate':1.4,'spo2':96,'fio2':40,'peep':5,
             'cr':1.1,'k':4.1,'ph':7.39,'motor':6,'verbal':4,'sed':4}
    units = {'hr':'bpm','map':'mmHg','lactate':'mmol/L','spo2':'%','fio2':'%',
             'peep':'cmH2O','cr':'mg/dL','k':'mmol/L','ph':'','motor':'','verbal':'','sed':''}
    events=[]
    for t in range(0, 481, 30):
        for key, value in bases.items():
            lab=key in ('lactate','cr','k','ph')
            if lab and t%120:
                continue
            delta = (t//30)%4 if key=='hr' else ((t//30)%3-1)*2 if key=='map' else 0
            events.append({'id':f'{key}_{t}','t':t,'a':None if lab else t+8,
                           'k':key,'v':round(value+delta,2),'u':units[key],
                           'src':f'{"LABEVENTS" if lab else "CHARTEVENTS"}:{key}_{t}'})
    events.append({'id':'infusion','t':100,'a':105,'k':'drug','v':1.2,'u':'mg',
                   'rate':0.03,'rate_unit':'mcg/kg/min','end':280,'src':'INPUTEVENTS:1'})
    notes=[
        {'id':'note_before','t':210,'a':215,'category':'Nursing','description':'Progress note',
         'text':'SYNTHETIC DEMONSTRATION — NOT A PATIENT RECORD.\n\nAwake and following commands. Observations and support recorded above. Review the trajectory alongside the clinical notes.\n\nThis text exists only to exercise the annotation interface.',
         'src':'NOTEEVENTS:1','availability_basis':'storetime'},
        {'id':'note_window','t':250,'a':280,'category':'Physician','description':'ICU progress note',
         'text':'SYNTHETIC DEMONSTRATION — NOT A PATIENT RECORD.\n\nSupport requirements unchanged in this interval. Reassess the overall direction with the physiological observations.\n\nThis note was filed after the selected decision time. It remains available for hindsight review.',
         'src':'NOTEEVENTS:2','availability_basis':'storetime'},
        {'id':'note_later','t':380,'a':395,'category':'Physician','description':'Later review',
         'text':'SYNTHETIC DEMONSTRATION — NOT A PATIENT RECORD.\n\nLater documentation provides additional context for the earlier course. Do not treat its release time as earlier than it was.\n\nLiteral markup must stay text: <img src=x onerror="window.injected=true">.',
         'src':'NOTEEVENTS:3','availability_basis':'storetime'},
        {'id':'note_day','t':0,'a':None,'category':'Discharge summary','description':'Date-only report',
         'text':('SYNTHETIC date-only report. Exact timing is unknown.\n'
                 'Chief Complaint: synthetic breathlessness\n'
                 'Major Surgical or Invasive Procedure: none\n'
                 'Brief Hospital Course: The synthetic course ran from admission to '
                 'discharge without a real patient being involved.\n'
                 'Discharge Diagnosis: synthetic demonstration\n'
                 'Discharge Condition: synthetic and stable\n'),
         'date_only':True,'src':'NOTEEVENTS:4','availability_basis':'unknown_date_only'},
        # A previous admission's summary. It must be counted as background and
        # never quoted into this stay's synopsis.
        {'id':'note_prior','t':-120000,'a':None,'category':'Discharge summary',
         'description':'Earlier admission',
         'text':('Chief Complaint: prior-admission-only-secret\n'
                 'Brief Hospital Course: prior-admission-only-secret course.\n'),
         'date_only':True,'src':'NOTEEVENTS:5',
         'availability_basis':'prior_admission_end_of_chartdate'},
    ]
    # Only the first is in the review subsample, and the label changes between
    # the two, so --windows review and --windows transitions both have something
    # to select.
    windows=[{'window_id':'w00270','start_min':240,'end_min':270,
              'in_review_subsample':True},
             {'window_id':'w00300','start_min':270,'end_min':300,
              'in_review_subsample':False}]
    patients=[]
    for index in (1,2):
        alias=f'demo_{index:02d}'
        folder=root/alias;folder.mkdir(exist_ok=True)
        payload={'version':'synthetic-test','patient_alias':alias,'age_years':64,
                 'sex':'F','first_care_unit':'Medical ICU',
                 'admission_diagnosis_text':'Synthetic demonstration case',
                 'dictionary':dictionary,'events':events,'notes':notes,'windows':windows}
        (folder/'payload.json').write_text(json.dumps(payload))
        if index==1:
            overall={'w00270':'deteriorating','w00300':'stable'}
            labels={'patient_alias':alias,'windows':[
                {'window_id':w['window_id'],
                 # The four 1A domains. Oracle content like any other, so the
                 # rationale carries the leak marker too.
                 'domain_status':{d:{'label':overall[w['window_id']] if d=='hemodynamic'
                                              else 'stable',
                                     'rationale':f'oracle-only-domain-secret {d}'}
                                  for d in ('hemodynamic','respiratory',
                                            'renal_metabolic','neurological')},
                 'patient_status':{'label':overall[w['window_id']],
                                   'rationale':'oracle-only-secret',
                                   'available_evidence_ids':['hr_210'],
                                   'hindsight_or_unknown_availability_ids':['note_later']},
                 'acute_problems_assessable':True,
                 'acute_problems':[{'problem_name':'Proposed circulatory problem',
                                    'problem_key':'oracle-only-key','domain':'hemodynamic',
                                    'rationale':'Proposed AI explanation',
                                    'available_evidence_ids':['map_240'],
                                    'hindsight_or_unknown_availability_ids':[]}],
                 'uncertainties':[]} for w in windows]}
            (folder/'annotation_resolved.json').write_text(json.dumps(labels))
        patients.append({'alias':alias,'subject_id':index,'icustay_id':index,
                         'panel_onsets_hours':{'vaso':4.0,'vent':None,'sepsis':None,
                                               'aki':None,'death':None}})
    (root/'manifest.json').write_text(json.dumps({'patients':patients,'window_scheme':'synthetic'}))
    return root


def make_ov_run(root):
    """--mode suggestion: the Oracle check as the physicians do it (oracle_validation_v5 layout: the Oracle's
    label preselected, What matters here, the reasons per answer, the Oracle's task). Synthetic only: the payload
    of make_run, three half hours, every word below written for this demonstration."""
    root = make_run(root)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from icu_gold.contract import oracle_task
    task = oracle_task()
    windows = [{'window_id': f'w{e:05d}', 'start_min': e - 30, 'end_min': e, 'in_review_subsample': True}
               for e in (150, 270, 390)]
    label = {'w00150': 'deteriorating', 'w00270': 'stable', 'w00390': 'improving'}
    why = {'w00150': 'Synthetic demonstration: norepinephrine was started at 1:40 to hold the mean arterial '
                     'pressure near 76 mmHg; heart rate drifted up to 91/min. Respiratory and neurological '
                     'status unchanged.',
           'w00270': 'Synthetic demonstration: on a low, unchanged norepinephrine dose the pressure held at '
                     '76-78 mmHg and lactate stayed at 1.4 mmol/L; nothing else moved.',
           'w00390': 'Synthetic demonstration: norepinephrine was stopped at 4:40 and the pressure held without '
                     'it; heart rate settled to 88/min.'}
    cites = {'w00150': ['infusion', 'map_120', 'hr_150'], 'w00270': ['infusion', 'map_240', 'lactate_240'],
             'w00390': ['map_360', 'hr_390', 'note_later']}
    findings = {w: [
        {'system': 'hemodynamic', 'finding': {'w00150': 'Norepinephrine from 1:40 at 0.03 mcg/kg/min; MAP 76-78 mmHg, HR 88-91/min.',
                                              'w00270': 'Norepinephrine unchanged at 0.03 mcg/kg/min; MAP 76-78 mmHg; lactate 1.4 mmol/L.',
                                              'w00390': 'No vasopressor since 4:40; MAP 74-78 mmHg, HR 88/min.'}[w],
         'evidence_ids': cites[w][:2], 'after_window': False},
        {'system': 'respiratory', 'finding': 'FiO2 40 %, PEEP 5 cmH2O, SpO2 96 %.',
         'evidence_ids': [f'fio2_{int(w[1:]) - 30}'], 'after_window': False},
        {'system': 'renal_metabolic', 'finding': 'Creatinine 1.1 mg/dL, potassium 4.1 mmol/L.',
         'evidence_ids': ['cr_120' if w == 'w00150' else 'cr_240' if w == 'w00270' else 'cr_360'], 'after_window': False},
        {'system': 'neurological', 'finding': 'GCS motor 6, verbal 4; Riker-SAS 4.',
         'evidence_ids': [f'motor_{int(w[1:]) - 30}'], 'after_window': False}] for w in label}
    reasons = {
        'w00150': {'deteriorating': [{'point': 'A vasopressor was started', 'because': 'norepinephrine from 1:40',
                                      'evidence_ids': ['infusion']}],
                   'stable': [{'point': 'The pressure itself held', 'because': 'MAP 76-78 mmHg',
                               'evidence_ids': ['map_120']}],
                   'improving': []},
        'w00270': {'deteriorating': [{'point': 'Still on a vasopressor', 'because': 'norepinephrine running',
                                      'evidence_ids': ['infusion']}],
                   'stable': [{'point': 'Nothing moved', 'because': 'same dose, MAP and lactate unchanged',
                               'evidence_ids': ['map_240', 'lactate_240']}],
                   'improving': []},
        'w00390': {'improving': [{'point': 'Support was withdrawn', 'because': 'norepinephrine stopped at 4:40',
                                  'evidence_ids': ['map_360']}],
                   'stable': [{'point': 'Values barely changed', 'because': 'MAP 74-78 mmHg throughout',
                               'evidence_ids': ['map_360']}],
                   'deteriorating': []}}
    patients = []
    for index in (1, 2):
        alias = f'demo_{index:02d}'
        folder = root / alias
        payload = json.loads((folder / 'payload.json').read_text())
        payload['windows'] = windows
        (folder / 'payload.json').write_text(json.dumps(payload))
        labels = {'patient_alias': alias, 'windows': [
            {'window_id': w, 'patient_status': {'label': label[w], 'rationale': why[w],
                                                'available_evidence_ids': cites[w],
                                                'hindsight_or_unknown_availability_ids': []},
             'domain_status': {d: {'label': label[w] if d == 'hemodynamic' else 'stable',
                                   'rationale': ('Synthetic demonstration: see the overall reasoning.'
                                                 if d == 'hemodynamic' else 'Synthetic demonstration: unchanged.')}
                               for d in ('hemodynamic', 'respiratory', 'renal_metabolic', 'neurological')},
             'acute_problems_assessable': False, 'acute_problems': [], 'uncertainties': []} for w in label]}
        (folder / 'annotation_resolved.json').write_text(json.dumps(labels))
        (folder / 'annotation_run.json').write_text(json.dumps(
            {'alias': alias, 'status': 'valid', 'model_requested': 'synthetic demonstration',
             'prompt_provenance': {'prompt_version': task['prompt_version'],
                                   'instructions_sha256': task['instructions_sha256']}}))
        (folder / 'key_findings.json').write_text(json.dumps(
            {'version': 'bsc-key-findings-v7', 'model': 'synthetic demonstration', 'effort': '-', 'backend': '-',
             'windows': findings, 'arguments': reasons}))
        patients.append({'alias': alias, 'subject_id': index, 'icustay_id': index,
                         'panel_onsets_hours': {'vaso': 1.67, 'vent': None, 'sepsis': None, 'aki': None, 'death': None},
                         'window_ends_min': [150, 270, 390], 'study_window_ids': list(label)})
    (root / 'manifest.json').write_text(json.dumps({'patients': patients, 'window_scheme': 'synthetic'}))
    (root / 'oracle_validation.json').write_text(json.dumps(
        {'version': 'icu_gold_oracle_validation_v1', 'name': 'synthetic_demonstration', 'seed': 1,
         'readers': ['DEMO'], 'patients': [p['alias'] for p in patients], 'windows_per_patient': 3,
         'protocol': 'synthetic demonstration of the B.Sc. Oracle check (suggestion view)'}))
    return root


def args_for(root, **overrides):
    defaults = dict(operator='TEST',mode='independent',only=None,windows='all',
                    out=Path(root)/'reviews',inspect=False,
                    # The developer panel is off in every fixture unless a test
                    # asks for it: the console's default has to stay blind.
                    developer=False,agent_dir=None,ml_predictions=None,
                    # As on the command line: the problem list is not asked.
                    ask_problems=False)
    return SimpleNamespace(**(defaults | overrides))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workdir',type=Path,required=True)
    parser.add_argument('--mode',choices=('independent','assisted','suggestion'),default='independent')
    parser.add_argument('--inspect',action='store_true')
    opts=parser.parse_args()
    root=opts.workdir/'run'
    if not (root/'manifest.json').exists():
        (make_ov_run if opts.mode=='suggestion' else make_run)(root)
    args=args_for(opts.workdir);args.mode=opts.mode;args.inspect=opts.inspect
    if opts.mode=='suggestion':   # the Oracle check (label_review_gui --oracle-validation ... --view suggestion)
        args.mode='independent';args.oracle_validation=root;args.view='suggestion'
    console=Console(root,args)
    handler=type('FixtureHandler',(Handler,),{'console':console})
    server=ThreadingHTTPServer(('127.0.0.1',0),handler)
    print(json.dumps({'url':f'http://127.0.0.1:{server.server_port}',
                      'records':str(console.records_path)}),flush=True)
    try:server.serve_forever()
    finally:server.server_close()
