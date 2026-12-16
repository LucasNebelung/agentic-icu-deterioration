"""Review integrity checks on synthetic data; no clinical labels or model calls."""
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from review_fixture import make_run, args_for
from label_review_gui import STATUS_DOMAINS, Console, Handler, clean_review


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.run=make_run(self.root/'run')
        # Most tests here exercise the problem list, so they switch it on;
        # test_problem_list_is_off_by_default covers the console's default.
        self.args=args_for(self.root,ask_problems=True)
        self.console=Console(self.run,self.args)
        self.review={'patient_status':{'label':'stable','rationale':'Synthetic assessment'},
                     'acute_problems_assessable':True,
                     'acute_problems':[{'problem_name':'Clinician-entered problem',
                                        'rationale':'Grounded in synthetic notes'}]}

    def tearDown(self):self.temp.cleanup()

    def submit(self,review=None,revision=0):
        return self.console.submit({'index':0,'expected_revision':revision,
                                    'review':self.review if review is None else review})

    def test_independent_includes_unlabelled_patients_without_oracle_leak(self):
        self.assertEqual(len(self.console.queue),4)
        for i in range(4):
            data=self.console.case_payload(i)
            text=json.dumps(data)
            self.assertNotIn('oracle-only',text)
            self.assertNotIn('oracle',data)
            self.assertIsNone(data['saved_review'])
            self.assertEqual(len(data['records']),len(self.console.cases[data['patient']['alias']].records))

    def test_assisted_prefills_only_labelled_windows(self):
        self.args.mode='assisted';console=Console(self.run,self.args)
        self.assertEqual(len(console.queue),2)
        self.assertEqual(console.case_payload(0)['oracle']['patient_status']['rationale'],'oracle-only-secret')
        console.submit({'index':0,'expected_revision':0,'review':self.review})
        record=json.loads(console.records_path.read_text())
        self.assertEqual(record['label_source'],'assisted_correction')
        self.assertEqual(record['original_annotation']['patient_status']['label'],'deteriorating')
        self.assertEqual(record['review']['patient_status']['label'],'stable')
        # The clinician is never asked for citations, so none are stored.
        self.assertNotIn('evidence_ids',json.dumps(record['review']))

    def test_synopsis_quotes_this_admission_and_only_counts_earlier_ones(self):
        syn=self.console.case_payload(0)['synopsis']
        self.assertIn('Medical ICU',syn['headline'])
        self.assertIn('Synthetic demonstration case',syn['headline'])
        titles={sec['title']:sec['text'] for sec in syn['sections']}
        self.assertIn('Hospital course',titles)
        self.assertIn('without a real patient',titles['Hospital course'])
        self.assertEqual(titles['Presenting complaint'],'synthetic breathlessness')
        # A previous admission is background: counted, never quoted.
        self.assertEqual(syn['prior_summaries'],1)
        self.assertNotIn('prior-admission-only-secret',json.dumps(syn))
        # Documented onsets come from panel_onsets, in minutes, sorted.
        self.assertEqual(syn['documented'],
                         [{'key':'vaso','what':'vasopressor or inotrope','at_min':240.0}])
        self.assertIsNone(syn['no_summary_reason'])

    def test_the_physician_answers_one_overall_direction_as_realicu_asked(self):
        from icu_gold.label_definitions import PHYSICIAN_STATUSES
        self.assertEqual(PHYSICIAN_STATUSES, ('improving','stable','deteriorating'))
        case=self.console.cases['demo_01'];window=case.windows['w00270']
        for label in PHYSICIAN_STATUSES:
            result=clean_review(case,window,{'patient_status':{'label':label},
                                             'acute_problems_assessable':True,'acute_problems':[]})
            self.assertEqual(result['patient_status']['label'],label)
            self.assertNotIn('domain_status',result)
        # no escape: RealICU's physicians had three options, not four
        with self.assertRaises(ValueError):
            clean_review(case,window,{'patient_status':{'label':'insufficient_data'},
                                      'acute_problems_assessable':True,'acute_problems':[]})
        web=Path(__file__).resolve().parents[1]/'tools'/'review_web'
        page=(web/'index.html').read_text(); script=(web/'app.js').read_text()
        self.assertIn('id="direction-choice"',page)
        self.assertNotIn('domain-grid',page+script)
        self.assertIn('patient_status: { label: S.review.patient_status.label',script)
        # the domains still travel, for the reference panels, never as questions
        data=self.console.case_payload(0)
        self.assertEqual([d['key'] for d in data['domains']],list(STATUS_DOMAINS))

    def test_window_filters_select_the_declared_subsets(self):
        # A dense run is the right grid to annotate and the wrong one to hand a
        # clinician whole, so both subsets are checked against the fixture's
        # two windows: only w00270 is in the review subsample, and the label
        # changes between the two.
        self.args.mode='assisted'
        self.args.windows='review'
        review=Console(self.run,self.args)
        self.assertEqual([w for _,w in review.queue],['w00270'])
        self.args.windows='transitions'
        turns=Console(self.run,self.args)
        self.assertEqual([w for _,w in turns.queue],['w00270','w00300'])

    def test_domain_status_reaches_assisted_and_never_independent(self):
        # Rendered before the mode is flipped: Console keeps a reference to
        # args, so mutating it would retroactively unblind the console built
        # in setUp.
        blind=[json.dumps(self.console.case_payload(i))
               for i in range(len(self.console.queue))]
        self.args.mode='assisted';console=Console(self.run,self.args)
        domains=console.case_payload(0)['oracle']['domain_status']
        self.assertEqual(sorted(domains),
                         ['hemodynamic','neurological','renal_metabolic','respiratory'])
        self.assertEqual(domains['hemodynamic']['label'],'deteriorating')
        for text in blind:
            self.assertNotIn('oracle-only-domain-secret',text)


    # -- the developer panel -------------------------------------------------
    #
    # It exists to break the console's central property on purpose, so the
    # tests that matter are about *when* it breaks it: never by default, and
    # always on the record when it does.

    def _agent_dir(self):
        """A synthetic status run for the first queued window. No patient data."""
        alias, wid = self.console.queue[0]
        stay = self.console.cases[alias].entry['icustay_id']
        end = self.console.cases[alias].windows[wid]['end_min']
        folder = self.root / 'agent'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f'case_{stay}_realistic_t{end}_status.json').write_text(json.dumps({
            'metadata': {'icustay_id': stay, 'model': 'synthetic', 'boundary_mode': 'realistic',
                         'enforce_storetime': True, 'assessment_grace_minutes': 60,
                         'interlocutor_consulted': False, 'finished_by_agent': True},
            'boundary': {'n_accesses': 3, 'max_offset_served': end - 1,
                         'violations': [], 'late_entry_accesses': []},
            'conversation': {'icu_physician': [
                {'role': 'system', 'content': 'agent-only-system-secret'},
                {'role': 'user', 'content': 'handover'},
                {'role': 'assistant', 'tool_calls': [{'id': 't1', 'type': 'function',
                 'function': {'name': 'Vitals', 'arguments': '{}'}}]},
                {'role': 'tool', 'name': 'Vitals', 'content': 'agent-only-tool-secret'},
            ]},
            'tool_log': [{'tool': 'FinishStatus', 'arguments': {
                'clinical_picture': 'synthetic', 'most_informative_missing_data': 'none',
                'uncertainty': 'none'}}],
            'status': {'window_id': wid, 'window_start_min': end - 30, 'window_end_min': end,
                       'student': {
                           'patient_status': {'label': 'stable', 'rationale': 'agent-only-verdict-secret'},
                           'domain_status': {d: {'label': 'stable', 'rationale': 'r'}
                                             for d in STATUS_DOMAINS},
                           'key_evidence': 'e', 'what_would_change_this': 'w'}},
        }))
        return folder

    def test_agent_run_never_reaches_a_console_without_the_flag(self):
        folder = self._agent_dir()
        # The flag is off; the directory exists and is full. Nothing may leak,
        # including through a window that has a run.
        self.args.agent_dir = folder
        console = Console(self.run, self.args)
        self.assertEqual(console.agent, {})
        for i in range(len(console.queue)):
            text = json.dumps(console.case_payload(i))
            self.assertNotIn('agent-only', text)
            payload = console.case_payload(i)
            for key in ('agent', 'ladder_labels', 'developer', 'oracle'):
                self.assertNotIn(key, payload)

    def test_developer_flag_exposes_the_run_and_stamps_every_saved_review(self):
        folder = self._agent_dir()
        self.args.agent_dir = folder
        self.args.developer = True
        console = Console(self.run, self.args)
        data = console.case_payload(0)
        self.assertTrue(data['developer'])
        self.assertEqual(data['agent']['patient_status']['label'], 'stable')
        # The system prompt is not part of the conversation the panel shows.
        self.assertNotIn('agent-only-system-secret', json.dumps(data['agent']))
        self.assertIn('agent-only-tool-secret', json.dumps(data['agent']))
        kinds = [s['kind'] for s in data['agent']['conversation']]
        self.assertEqual(kinds, ['handover', 'call', 'result'])

        # A window with no run says so, rather than showing an empty panel.
        other = next(i for i in range(len(console.queue))
                     if console.queue[i] != console.queue[0])
        self.assertIsNone(console.case_payload(other)['agent'])

        # Both switches have something to show: the Oracle's label for this
        # window, and a label per ladder row for whichever of the two exists.
        self.assertIn('oracle', data)
        alias, wid = console.queue[0]
        self.assertEqual(data['ladder_labels'][wid]['agent'], 'stable')

        # Developer reviews never share a file with blind ones.
        self.assertIn('-developer_', console.records_path.name)

        # Saving stamps the flag, and separately which switch was on.
        console.case_payload(0)
        record = console.submit({'index': 0, 'expected_revision': 0,
                                 'review': self.review,
                                 'shown_hindsight_labels': True,
                                 'shown_agent_assessment': True})
        self.assertTrue(record['ok'])
        saved = json.loads(console.records_path.read_text().splitlines()[-1])
        self.assertTrue(saved['developer_mode'])
        self.assertTrue(saved['hindsight_labels_shown'])
        self.assertTrue(saved['agent_assessment_shown'])
        self.assertTrue(saved['agent_run_available'])
        self.assertEqual(saved['agent_answer']['patient_status']['label'], 'stable')

    def test_developer_review_with_both_switches_off_is_marked_as_such(self):
        self.args.agent_dir = self._agent_dir()
        self.args.developer = True
        console = Console(self.run, self.args)
        console.case_payload(0)
        console.submit({'index': 0, 'expected_revision': 0, 'review': self.review})
        saved = json.loads(console.records_path.read_text().splitlines()[-1])
        self.assertTrue(saved['developer_mode'])
        self.assertFalse(saved['hindsight_labels_shown'])
        self.assertFalse(saved['agent_assessment_shown'])


    def _ml_table(self):
        """Synthetic out-of-fold predictions for the first queued stay.

        Keyed the way the notebook keys them, by run-directory prefix, and
        with ``y_true`` carrying a marker: the Oracle's label rides along in
        the real table and must never reach the page through this switch.
        """
        import pandas as pd
        alias, wid = self.console.queue[0]
        end = self.console.cases[alias].windows[wid]['end_min']
        prefix = f"{Path(self.run).name.split('_')[0]}_"
        rows = []
        for d, pred in zip(STATUS_DOMAINS, (-1, 0, 1, 0)):
            rows.append(dict(alias=prefix + alias, window_id=wid, end_min=end, row=0,
                             monitor_in_window=True, domain=d, y_true=-7.0, y_pred=pred,
                             y_majority=0, p_det=0.61 if pred == -1 else 0.1,
                             p_stable=0.3, p_imp=0.09 if pred == -1 else 0.6, scored=True))
        # A row for another run's patient with the same alias: it must not attach.
        rows.append(dict(rows[0], alias='otherrun_' + alias))
        path = self.root / 'ml' / 'loso_predictions.parquet'
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(path)
        shap = []
        for d in STATUS_DOMAINS:
            for signal, c in (('Heart rate', -1.5), ('Cuff blood pressure', 0.9), ('SpO2', 0.2)):
                shap.append(dict(alias=prefix + alias, window_id=wid, end_min=end, domain=d,
                                 signal=signal, contribution=c, top_feature='HR_h24_median',
                                 top_contribution=c, top_value=66.0, bias=-3.0,
                                 logodds_det_vs_stable=-3.4))
        pd.DataFrame(shap).to_parquet(path.parent / 'loso_shap.parquet')
        (path.parent / 'loso_scores.csv').write_text(
            'domain,model,n,accuracy,balanced_acc,macro_f1,qw_kappa,det_recall,det_precision,'
            'det_auroc_pooled,det_auroc_within,det_patients\n'
            'hemodynamic,LightGBM,10,0.7,0.37,0.37,0,0.1,0.7,0.84,0.70,8\n')
        return path

    def test_ml_predictions_need_the_flag_and_never_carry_the_oracle_label(self):
        path = self._ml_table()
        self.args.ml_predictions = path
        blind = Console(self.run, self.args)
        self.assertIsNone(blind.ml)
        self.assertNotIn('ml', blind.case_payload(0))

        self.args.developer = True
        console = Console(self.run, self.args)
        data = console.case_payload(0)
        self.assertEqual(data['ml']['domains']['hemodynamic']['label'], 'deteriorating')
        self.assertEqual(data['ml']['domains']['hemodynamic']['p']['det'], 0.61)
        self.assertEqual(data['ml_meta']['scores']['hemodynamic']['det_auroc_within'], 0.7)
        alias, wid = console.queue[0]
        self.assertEqual(data['ladder_labels'][wid]['ml']['hemodynamic']['p_det'], 0.61)
        why = data['ml']['domains']['hemodynamic']['why']
        self.assertEqual([x['signal'] for x in why['signals']],
                         ['Heart rate', 'Cuff blood pressure', 'SpO2'])     # by |contribution|
        self.assertEqual(why['signals'][0]['feature'], 'heart rate, median over 24 h')
        self.assertTrue(data['ml_meta']['why_available'])
        text = json.dumps(data)
        self.assertNotIn('y_true', text)
        self.assertNotIn('-7.0', text)
        # The other run's same-alias row did not attach.
        self.assertEqual(len(console.ml), 1)

    def test_the_default_ml_model_is_the_overall_one(self):
        # The physician is asked the overall direction, so the ML switch shows
        # the model trained on the Oracle's overall label unless told otherwise.
        from icu_gold import ml_runs
        self.assertEqual(ml_runs.DEFAULT_PREDICTIONS.parent.name, 'lgbm_overall_all')
        if ml_runs.DEFAULT_PREDICTIONS.exists():
            import pandas as pd
            table = pd.read_parquet(ml_runs.DEFAULT_PREDICTIONS, columns=['domain'])
            self.assertEqual(set(table.domain), {'overall'})

    def test_ml_switch_is_stamped_on_the_saved_review(self):
        self.args.ml_predictions = self._ml_table()
        self.args.developer = True
        console = Console(self.run, self.args)
        console.case_payload(0)
        console.submit({'index': 0, 'expected_revision': 0, 'review': self.review,
                        'shown_ml_model': True})
        saved = json.loads(console.records_path.read_text().splitlines()[-1])
        self.assertTrue(saved['ml_model_shown'])
        self.assertFalse(saved['agent_assessment_shown'])


    def test_one_source_of_truth_for_what_the_labels_mean(self):
        """The physician, the Oracle and the blinded agent get the same words.

        The console serves the definitions from icu_gold.label_definitions, the
        Oracle's prompt is built from that module, and the agent imports it. If
        any of the three drifts, this fails.
        """
        import sys
        from icu_gold import contract, label_definitions as defs
        handler = type('TestHandler', (Handler,), {'console': self.console})
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with urlopen(f'http://127.0.0.1:{server.server_port}/session') as response:
                served = json.load(response)['definitions']
        finally:
            server.shutdown()
        self.assertEqual(served, json.loads(json.dumps(defs.for_console())))
        # the console's four labels are 1A's, verbatim
        self.assertEqual(set(served['labels']), set(STATUS_DOMAINS) and set(defs.STATUSES))
        for label, sentence in served['labels'].items():
            self.assertIn(f'- {label}: {sentence}', defs.REALICU_1A)
        # the Oracle's prompt contains both texts, byte for byte
        self.assertIn(defs.REALICU_1A, contract.PROMPT)
        self.assertIn(defs.ORACLE_DOMAIN_REPORTING, contract.PROMPT)
        self.assertIn(defs.REALICU_1B, contract.PROMPT)
        self.assertEqual(served['realicu_1b'], defs.REALICU_1B)
        self.assertEqual(served['problem_reporting'], defs.PROBLEM_REPORTING)
        # and so does the agent's, when the sibling port is present
        mira = Path(__file__).resolve().parents[2] / 'agent' / 'src'
        if mira.exists():
            sys.path.insert(0, str(mira))
            try:
                import status_assessment as sa
                sections = sa.status_task_sections(210, 240)
                self.assertIn(defs.REALICU_1A_1B, sections)
                # v7: the agent answers three, the Oracle may also abstain; every other
                # extension paragraph is byte-identical between the two
                self.assertIn(defs.ANSWER_SET, sections)
                self.assertNotIn(defs.ANSWER_SET, contract.PROMPT)
                self.assertIn(defs.ORACLE_ANSWER_SET, contract.PROMPT)
                self.assertNotIn(defs.ORACLE_ANSWER_SET, sections)
                self.assertEqual(tuple(sa.Status.__args__), defs.ANSWER_STATUSES)
                self.assertEqual(contract.WINDOW['properties']['patient_status']['properties']
                                 ['label']['enum'], list(defs.STATUSES))
                self.assertNotIn('Give a domain insufficient_data', contract.PROMPT + sections)
                oracle_twin = {defs.ANSWER_SET: defs.ORACLE_ANSWER_SET,
                               defs.DOMAIN_REPORTING: defs.ORACLE_DOMAIN_REPORTING}
                for paragraph in defs.EXTENSIONS:
                    self.assertIn(paragraph, sections)
                    self.assertIn(oracle_twin.get(paragraph, paragraph), contract.PROMPT)
                self.assertIs(sa.defs, defs)
                for gone in ('Calling the four labels', 'derivative, not the level'):
                    self.assertNotIn(gone, sections)
            except ImportError:
                pass   # pydantic missing in this interpreter: the port is tested there


    def test_patient_picker_lists_every_run_and_switches_between_them(self):
        """The catalogue covers every run beside the open one, and switching
        keeps the session: same token, same reviewer, the other run's windows."""
        import shutil
        second = self.root / 'other_run'
        shutil.copytree(self.run, second)
        handler = type('TestHandler', (Handler,), {'console': self.console})
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(url + '/session') as response:
                session = json.load(response)
            names = {r['run'] for r in session['catalogue']}
            self.assertEqual(names, {Path(self.run).name, 'other_run'})
            self.assertEqual(session['current_run'], Path(self.run).name)
            some = session['catalogue'][0]['patients'][0]
            for key in ('alias', 'icustay_id', 'diagnosis', 'windows', 'also_in'):
                self.assertIn(key, some)
            # the same stays are in both runs, so each says so
            self.assertTrue(all(p['also_in'] for r in session['catalogue'] for p in r['patients']))

            body = json.dumps({'run': 'other_run'}).encode()
            with self.assertRaises(HTTPError) as error:      # no token, no switch
                urlopen(Request(url + '/switch', data=body, headers={'Content-Type': 'application/json'}))
            self.assertEqual(error.exception.code, 403)
            bad = json.dumps({'run': '../../etc'}).encode()
            with self.assertRaises(HTTPError) as error:      # only runs in the catalogue
                urlopen(Request(url + '/switch', data=bad, headers={
                    'Content-Type': 'application/json', 'X-Review-Token': self.console.token}))
            self.assertEqual(error.exception.code, 400)
            with urlopen(Request(url + '/switch', data=body, headers={
                    'Content-Type': 'application/json', 'X-Review-Token': self.console.token})) as response:
                self.assertTrue(json.load(response)['ok'])
            self.assertEqual(handler.console.rundir.name, 'other_run')
            self.assertEqual(handler.console.token, self.console.token)
            # Reviews are keyed by the content reviewed, not the folder name:
            # an identical copy is the same review task and resumes the same
            # file, so nothing is reviewed twice by accident.
            self.assertEqual(handler.console.run_id, self.console.run_id)
        finally:
            server.shutdown()

    def test_free_text_problems_and_availability_survive_save_and_resume(self):
        self.console.case_payload(0)
        self.submit()
        resumed=Console(self.run,self.args)
        data=resumed.case_payload(0)
        saved=data['saved_review']
        self.assertEqual(saved['acute_problems'][0]['problem_name'],'Clinician-entered problem')
        self.assertEqual(saved['patient_status']['label'],'stable')
        self.assertNotIn('domain_status',saved)
        self.assertEqual(data['revision'],1)
        self.assertNotIn('oracle-only',json.dumps(data))
        record=json.loads(resumed.records_path.read_text())
        self.assertEqual(record['adjudication_status'],'unadjudicated')
        self.assertEqual(record['label_source'],'independent_clinician')
        self.assertNotIn('original_annotation',record)

    def test_problem_list_is_off_by_default(self):
        # Left out of the physician evaluation for now (2026-09-22): the review
        # is the overall direction alone, and the record says the list was not
        # asked rather than looking like an empty one.
        console=Console(self.run,args_for(self.root/'default'))
        self.assertTrue(console.submit({'index':0,'expected_revision':0,
            'review':{'patient_status':{'label':'deteriorating','rationale':'x'}}})['ok'])
        record=json.loads(console.records_path.read_text())
        self.assertEqual(record['review'],{'patient_status':{'label':'deteriorating',
                                                             'rationale':'x'}})
        self.assertIs(record['acute_problems_asked'],False)
        with self.subTest('a list sent anyway is not recorded'):
            case=console.cases['demo_01']
            result=clean_review(case,case.windows['w00270'],self.review)
            self.assertNotIn('acute_problems',result)
        page=(Path(__file__).resolve().parents[1]/'tools'/'review_web'/'index.html').read_text()
        self.assertIn('id="q-problems" hidden',page)

    def test_none_and_unassessable_remain_distinct(self):
        case=self.console.cases['demo_01'];window=case.windows['w00270']
        for flag in (True,False):
            result=clean_review(case,window,{
                'patient_status':{'label':'stable'},
                'acute_problems_assessable':flag,'acute_problems':[]},ask_problems=True)
            self.assertIs(result['acute_problems_assessable'],flag)

    def test_invalid_or_ungrounded_labels_rejected(self):
        for mutation in ('missing_direction','bad_direction','no_escape','no_overall',
                         'empty_problem','unassessable_list','duplicate'):
            with self.subTest(mutation=mutation):
                review=json.loads(json.dumps(self.review))
                if mutation=='missing_direction':review['patient_status']['label']=None
                if mutation=='bad_direction':review['patient_status']['label']='worsening'
                # RealICU's physicians had three options: no "cannot assess"
                if mutation=='no_escape':review['patient_status']['label']='insufficient_data'
                if mutation=='no_overall':del review['patient_status']
                if mutation=='empty_problem':review['acute_problems'][0]['problem_name']=' '
                if mutation=='unassessable_list':review['acute_problems_assessable']=False
                if mutation=='duplicate':review['acute_problems']*=2
                with self.assertRaises(ValueError):self.submit(review)
        self.assertFalse(self.console.records_path.exists())

    def test_stale_revision_rejected_and_edits_appended(self):
        self.submit()
        with self.assertRaises(FileExistsError):self.submit()
        self.review['acute_problems'][0]['problem_name']='Revised problem'
        self.submit(revision=1)
        lines=self.console.records_path.read_text().splitlines()
        self.assertEqual(len(lines),2)
        self.assertEqual(json.loads(lines[0])['review']['acute_problems'][0]['problem_name'],'Clinician-entered problem')
        self.assertEqual(Console(self.run,self.args).case_payload(0)['revision'],2)

    def test_inspect_cannot_write(self):
        self.args.inspect=True;self.console=Console(self.run,self.args)
        self.console.case_payload(0)
        with self.assertRaises(PermissionError):self.submit()
        self.assertFalse(Path(self.args.out).exists())

    def test_source_changes_create_separate_review_set(self):
        self.submit();first=self.console.records_path
        path=self.run/'demo_01/payload.json';p=json.loads(path.read_text())
        p['notes'][0]['text']+=' Corrected source.';path.write_text(json.dumps(p))
        updated=Console(self.run,self.args)
        self.assertNotEqual(first,updated.records_path)
        self.assertIsNone(updated.case_payload(0)['saved_review'])

    def test_http_mode_cannot_be_overridden_and_posts_require_session(self):
        handler=type('TestHandler',(Handler,),{'console':self.console})
        server=ThreadingHTTPServer(('127.0.0.1',0),handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        url=f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(url+'/case?i=0&stage=2&mode=assisted') as response:
                self.assertNotIn('oracle-only',response.read().decode())
            body=json.dumps({'index':0,'expected_revision':0,'review':self.review}).encode()
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(url+'/submit',data=body,headers={'Content-Type':'application/json'}))
            self.assertEqual(error.exception.code,403)
            with urlopen(Request(url+'/submit',data=body,headers={'Content-Type':'application/json',
                          'X-Review-Token':self.console.token})) as response:
                self.assertTrue(json.load(response)['ok'])
            for bad in ('-1','999','banana'):
                with self.assertRaises(HTTPError) as error:urlopen(url+'/case?i='+bad)
                self.assertEqual(error.exception.code,400)
        finally:server.shutdown();server.server_close();thread.join()




def write_agent_run(folder, stay, wid, end, label='stable', max_served=None,
                    prompt='status-v5-shared-three-labels'):
    """A synthetic blinded status run for one window. No patient data."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'case_{stay}_realistic_t{end}_status_none.json').write_text(json.dumps({
        'metadata': {'icustay_id': stay, 'model': 'synthetic', 'boundary_mode': 'realistic',
                     'enforce_storetime': True, 'assessment_grace_minutes': 0,
                     'interlocutor_consulted': False, 'finished_by_agent': True,
                     'status_prompt_provenance': {'status_prompt_version': prompt}},
        'boundary': {'n_accesses': 3,
                     'max_offset_served': end - 1 if max_served is None else max_served,
                     'violations': [], 'late_entry_accesses': []},
        'conversation': {'icu_physician': [
            {'role': 'system', 'content': 'agent-only-system-secret'},
            {'role': 'user', 'content': 'handover'},
            {'role': 'assistant', 'tool_calls': [{'id': 't1', 'type': 'function',
             'function': {'name': 'Vitals', 'arguments': '{}'}}]},
            {'role': 'tool', 'name': 'Vitals', 'content': 'agent-only-tool-secret'},
        ]},
        'tool_log': [{'tool': 'FinishStatus', 'arguments': {
            'clinical_picture': 'synthetic', 'most_informative_missing_data': 'none',
            'uncertainty': 'none'}}],
        'status': {'window_id': wid, 'window_start_min': end - 30, 'window_end_min': end,
                   # status_record joins the Oracle into the run file afterwards;
                   # it must never ride along to the physician.
                   'oracle': {'patient_status': {'label': 'deteriorating',
                                                 'rationale': 'oracle-only-joined-secret'}},
                   'student': {
                       'patient_status': {'label': label,
                                          'rationale': 'agent-only-verdict-secret'},
                       'domain_status': {d: {'label': label, 'rationale': 'r'}
                                         for d in STATUS_DOMAINS},
                       'key_evidence': 'e', 'what_would_change_this': 'w'}},
    }))
    return folder


class ValidationTests(unittest.TestCase):
    """--validation: arm P reads what the agent could read, then arm P+A.

    The properties that make it a validation and not a review: nothing after the
    window edge and no hindsight on the wire; the agent only after the first
    answer is locked; half hours in time order and never reopened; the Oracle
    never shown, only scored afterwards.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = make_run(self.root / 'run')
        self.agents = self.root / 'agent'
        write_agent_run(self.agents, 1, 'w00300', 300, 'deteriorating')
        write_agent_run(self.agents, 1, 'w00270', 270, 'stable')
        # demo_02 has a run but no Oracle label: no ground truth, not queued.
        write_agent_run(self.agents, 2, 'w00270', 270)
        self.args = args_for(self.root, validation=True, agent_dir=self.agents)
        self.console = Console(self.run, self.args)
        self.answer = {'patient_status': {'label': 'stable', 'rationale': 'mine'}}

    def tearDown(self):
        self.temp.cleanup()

    def step(self, index, step, label='stable', **extra):
        return self.console.submit({'index': index, 'step': step, **extra,
                                    'review': {'patient_status': {'label': label}}})

    def test_queue_is_answered_and_labelled_windows_in_time_order(self):
        self.assertEqual(self.console.queue, [('demo_01', 'w00270'), ('demo_01', 'w00300')])
        self.assertEqual(self.console.case_labels, {'demo_01': 'Case 1'})
        self.assertIn('validation_v1_', self.console.records_path.name)

    def test_step_one_is_the_record_as_the_agent_could_read_it(self):
        data = self.console.case_payload(0)
        ids = {r['id'] for r in data['records']}
        self.assertIn('hr_240', ids)                 # charted 240, stored 248
        self.assertNotIn('hr_270', ids)              # stored 278, after the 270 edge
        self.assertIn('lactate_240', ids)            # a lab: charted time decides
        self.assertNotIn('lactate_360', ids)
        self.assertIn('note_before', ids)
        self.assertNotIn('note_window', ids)         # written in the window, filed at 280
        self.assertNotIn('note_later', ids)
        self.assertNotIn('note_day', ids)            # this admission's discharge summary
        self.assertIn('note_prior', ids)             # an earlier admission's: the agent reads it (2026-12-07)
        self.assertIsNone(data['synopsis'])
        self.assertIsNone(data['summary'])
        self.assertNotIn('oracle', data)
        self.assertIsNone(data['validation']['agent'])
        self.assertEqual([w['window_id'] for w in data['ladder']], ['w00270'])
        self.assertEqual(data['patient']['alias'], 'Case 1')
        self.assertIsNone(data['navigation'][1]['window_id'])   # the future, unnamed
        text = json.dumps(data)
        for leak in ('demo_01', 'oracle-only', 'agent-only', 'synthetic course'):
            self.assertNotIn(leak, text)

    def test_with_the_agent_it_is_shown_from_the_start_and_the_answer_locks(self):
        self.args.arm = 'PA'
        self.console = Console(self.run, self.args)
        data = self.console.case_payload(0)
        self.assertEqual(data['validation']['step'], 'aided')
        agent = data['validation']['agent']
        self.assertEqual(agent['patient_status']['label'], 'stable')
        self.assertIn('agent-only-tool-secret', json.dumps(agent))
        self.assertNotIn('agent-only-system-secret', json.dumps(agent))
        text = json.dumps(data)
        self.assertNotIn('oracle-only', text)          # not even the joined copy
        self.assertNotIn('source_file', agent)
        with self.assertRaises(FileExistsError):
            self.step(0, 'unaided', 'deteriorating')    # no alone step in this arm
        result = self.step(0, 'aided', 'deteriorating', agent_trace_opened=True)
        self.assertEqual(result['next_index'], 1)
        with self.assertRaises(ValueError):
            self.console.case_payload(0)                # answered once: never reopened
        with self.assertRaises(ValueError):
            self.step(0, 'aided', 'stable')
        lines = [json.loads(x) for x in self.console.records_path.read_text().splitlines()]
        self.assertEqual([r['arm'] for r in lines], ['P+A'])
        aided = lines[0]
        self.assertNotIn('changed_from_unaided', aided)
        self.assertTrue(aided['agent_trace_opened'])
        self.assertEqual(aided['agent_answer']['patient_status']['label'], 'stable')
        self.assertEqual(aided['agent_answer']['prompt_version'], 'status-v5-shared-three-labels')
        self.assertNotIn('oracle-only', self.console.records_path.read_text())

    def test_half_hours_come_in_order(self):
        with self.assertRaises(ValueError):
            self.console.case_payload(1)
        with self.assertRaises(ValueError):
            self.step(1, 'unaided')
        with self.assertRaises(FileExistsError):
            self.step(0, 'aided')                        # arm P never sees the agent

    def test_a_restarted_session_resumes_at_the_next_half_hour(self):
        self.step(0, 'unaided')
        again = Console(self.run, self.args)
        self.assertEqual(again.frontier(), 1)
        self.assertEqual(again.case_payload(1)['validation']['step'], 'unaided')

    def test_preview_walks_through_without_writing(self):
        self.args.inspect = True
        console = Console(self.run, self.args)
        console.submit({'index': 0, 'step': 'unaided', 'review': self.answer})
        console.submit({'index': 1, 'step': 'unaided', 'review': self.answer})
        self.assertEqual(console.frontier(), 2)
        self.assertFalse(console.records_path.exists())

    def test_a_run_that_read_past_its_edge_is_left_out(self):
        write_agent_run(self.agents, 1, 'w00270', 270, max_served=275)
        console = Console(self.run, self.args)
        self.assertEqual(console.queue, [('demo_01', 'w00300')])
        self.assertEqual(console.dropped_agent_runs, [('demo_01', 'w00270')])

    def test_session_carries_no_run_names_aliases_or_agent_index(self):
        handler = type('TestHandler', (Handler,), {'console': self.console})
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(f'{base}/session') as response:
                session = json.load(response)
            request = Request(f'{base}/switch', data=b'{"run": "run"}', method='POST',
                              headers={'X-Review-Token': session['token'],
                                       'Content-Type': 'application/json'})
            with self.assertRaises(HTTPError):
                urlopen(request)
        finally:
            server.shutdown()
        self.assertTrue(session['validation'])
        self.assertEqual(session['catalogue'], [])
        self.assertIsNone(session['current_run'])
        self.assertEqual(session['agent_windows'], [])
        self.assertNotIn('demo_01', json.dumps(session))

    def test_arm_p_never_puts_the_agent_on_the_wire(self):
        self.args.arm = 'P'
        console = Console(self.run, self.args)
        self.assertIn('_P_', console.records_path.name)
        for index in range(len(console.queue)):
            data = console.case_payload(index)
            self.assertEqual(data['validation']['step'], 'unaided')
            self.assertIsNone(data['validation']['agent'])
            self.assertNotIn('agent-only', json.dumps(data))
            result = console.submit({'index': index, 'step': 'unaided', 'review': self.answer})
            self.assertEqual(result['next_index'], index + 1)     # one answer, done
        self.assertTrue(result['done'])
        record = json.loads(console.records_path.read_text().splitlines()[0])
        self.assertEqual((record['arm'], record['session_arm'], record['agent_shown']),
                         ('P', 'P', False))
        # Scored for arm A later, but never shown: the file is not served.
        self.assertEqual(record['agent_answer']['patient_status']['label'], 'stable')
        self.assertNotIn('changed_from_unaided', record)

    def test_arm_pa_shows_the_agent_from_the_start_and_asks_once(self):
        self.args.arm = 'PA'
        console = Console(self.run, self.args)
        data = console.case_payload(0)
        self.assertEqual(data['validation']['step'], 'aided')
        self.assertNotIn('unaided', data['validation'])   # no first answer to show
        self.assertEqual(data['validation']['agent']['patient_status']['label'], 'stable')
        with self.assertRaises(FileExistsError):
            console.submit({'index': 0, 'step': 'unaided', 'review': self.answer})
        result = console.submit({'index': 0, 'step': 'aided', 'review': self.answer,
                                 'agent_trace_opened': True})
        self.assertEqual(result['next_index'], 1)
        record = json.loads(console.records_path.read_text().splitlines()[0])
        self.assertEqual((record['arm'], record['session_arm'], record['agent_shown']),
                         ('P+A', 'PA', True))
        self.assertTrue(record['agent_trace_opened'])
        self.assertNotIn('changed_from_unaided', record)

    def test_each_arm_keeps_its_own_file(self):
        names = set()
        for arm in ('P', 'PA'):
            self.args.arm = arm
            names.add(Console(self.run, self.args).records_path.name)
        self.assertEqual(len(names), 2)

    def test_visibility_rules_match_the_agent_clock(self):
        from label_review_gui import agent_can_read
        note = {'type': 'note', 'name': 'Echo', 't': 0, 'a': None, 'date_only': True}
        self.assertFalse(agent_can_read(note, 1438))     # the whole day must have passed
        self.assertTrue(agent_can_read(note, 1439))
        for withheld in ('Discharge summary', 'Social Work', 'Case Management', 'Pharmacy'):
            self.assertFalse(agent_can_read({'type': 'note', 'name': withheld, 't': 0, 'a': 1},
                                            600))
        # an earlier admission's discharge summary is read (2026-12-07), from the end of its date
        earlier = {'type': 'note', 'name': 'Discharge summary', 't': -100000, 'a': -100000, 'date_only': True,
                   'availability_basis': 'prior_admission_end_of_chartdate'}
        self.assertTrue(agent_can_read(earlier, 0))
        self.assertFalse(agent_can_read({**earlier, 't': 0, 'a': 0}, 1438))
        old = {'type': 'measurement', 'source': 'LABEVENTS:1', 't': -2881, 'a': None}
        self.assertFalse(agent_can_read(old, 600))       # a lab before the 48 h floor
        self.assertTrue(agent_can_read({**old, 't': -2000}, 600))
        # every other source back to the start of the admission (2026-12-07), as the Oracle reads it
        self.assertTrue(agent_can_read({'type': 'measurement', 'source': 'PRESCRIPTIONS:1', 't': -9000,
                                        'a': -8000}, 600))
        self.assertTrue(agent_can_read({'type': 'note', 'name': 'ECG', 't': -9000, 'a': None,
                                        'date_only': True}, 600))
        stored = {'type': 'measurement', 'source': 'CHARTEVENTS:1', 't': 100, 'a': None}
        self.assertFalse(agent_can_read(stored, 600))    # a store stamp that is missing

    def test_results_count_from_when_they_came_back(self):
        # 2026-10-14: labs, cultures and radiology reports after their MIMIC-IV turnaround
        # (median), spans from their start with no end or total while they run.
        import os
        from label_review_gui import agent_can_read, agent_records
        os.environ.pop('MIRA_AVAILABILITY_QUANTILE', None)
        potassium = {'type': 'measurement', 'source': 'LABEVENTS:1', 'name': 'Potassium (Blood)',
                     't': 0, 'a': None}
        self.assertFalse(agent_can_read(potassium, 64))     # drawn, not back (median 65 min)
        self.assertTrue(agent_can_read(potassium, 65))
        copied = {**potassium, 'result_delay_min': 20.0}     # the ICU chart's own result time
        self.assertFalse(agent_can_read(copied, 19))
        self.assertTrue(agent_can_read(copied, 20))
        study = {'id': 'n1', 'type': 'note', 'name': 'Radiology', 'description': 'CHEST (PORTABLE AP)',
                 't': 10, 'a': 10, 'text': 'IMPRESSION: new left lower lobe consolidation'}
        self.assertFalse(agent_can_read(study, 258))        # study at 10, report median 249 min
        self.assertTrue(agent_can_read(study, 259))
        stub, = agent_records([study], 100)
        self.assertTrue(stub['pending'])
        self.assertEqual(stub['text'], '')                  # the impression stays out
        infusion = {'id': 'e1', 'type': 'measurement', 'source': 'INPUTEVENTS:1', 'name': 'IN NaCl',
                    't': 0, 'a': 500, 'value': 1000, 'extra': {'end': 480, 'rate': 100}}
        running, = agent_records([infusion], 60)             # stored at 500, read from its start
        self.assertEqual(running['extra'], {'end': 60, 'rate': 100, 'running': True,
                                            'running_for': '1 h'})
        self.assertIsNone(running['value'])                 # the row's total lies in the future
        self.assertEqual(agent_records([infusion], 600)[0]['extra']['end'], 480)
        film = {'id': 'e2', 'type': 'measurement', 'source': 'PROCEDUREEVENTS:2',
                'name': 'PROC Chest X-Ray', 't': 0, 'a': 200, 'extra': {'end': 1}}
        self.assertFalse(agent_can_read(film, 100))         # a single entry: stored at 200
        self.assertTrue(agent_can_read(film, 200))
        rows = [{'id': f'm{i}', 'type': 'measurement', 'source': f'MICROBIOLOGY:{i}',
                 'name': 'CULTURE BLOOD CULTURE', 't': 0, 'a': None, 'value': 'collected',
                 'extra': {'organism': 'ESCHERICHIA COLI', 'antibiotic': ab, 'interpretation': 'S'}}
                for i, ab in enumerate(('CEFEPIME', 'MEROPENEM'))]
        result = lambda cutoff: [r['extra'] for r in agent_records(rows, cutoff)]
        self.assertEqual(result(600), [{'result': 'result pending'}])
        self.assertEqual(result(1600), [{'result': 'positive, organism to follow'}])
        self.assertEqual(len(result(20000)), 2)             # final report: organism + sensitivities
        negative = [{**rows[0], 'extra': {}}]
        self.assertEqual([r['extra'] for r in agent_records(negative, 1600)],
                         [{'result': 'result pending'}])    # cannot be told from a positive yet
        self.assertEqual([r['extra'] for r in agent_records(negative, 9000)],
                         [{'result': 'no growth (final report)'}])

    def test_running_spans_show_now_not_the_future(self):
        # 2026-10-30, canary test: a span running at the edge showed its total duration and
        # how it would end. Now: rate, trend, time running, a fluid's volume so far.
        from label_review_gui import agent_records, running_now
        def row(i, name, t, end, **extra):
            return {'id': f'e{i}', 'type': 'measurement', 'source': f'INPUTEVENTS:{i}',
                    'name': f'IN {name}', 't': t, 'a': end + 1, 'value': 5.0, 'unit': 'mg',
                    'extra': {'end': end, **extra}}
        records = [
            row(1, 'Norepinephrine', 0, 120, rate=0.05, rate_unit='mcg/kg/min', order=7,
                status='Changed'),
            row(2, 'Norepinephrine', 120, 900, rate=0.08, rate_unit='mcg/kg/min', order=7,
                status='Stopped'),
            row(3, 'Vasopressin', 100, 900, rate=2.4, rate_unit='units/hour', order=8),
            row(4, 'NaCl 0.9%', 60, 900, rate=100, rate_unit='mL/hour', order=9),
            row(5, 'Potassium Chloride', 150, 300, original_amount=20),
            {'id': 'e6', 'type': 'measurement', 'source': 'PROCEDUREEVENTS:6',
             'name': 'PROC Invasive Ventilation', 't': 30, 'a': 3000, 'value': 2805, 'unit': 'min',
             'extra': {'end': 2835, 'location': None, 'status': 'FinishedRunning'}}]
        seen = {r['id']: r for r in agent_records(records, 180)}
        norepi = seen['e2']['extra']
        self.assertNotIn('status', norepi)                       # how it ended is future
        self.assertEqual(norepi['trend'], {'direction': 'up', 'previous': '0.05 mcg/kg/min',
                                           'changed': 120})
        self.assertEqual(seen['e2']['a'], 120)                   # not the time it was closed
        self.assertEqual((seen['e3']['extra']['rate'], seen['e3']['extra']['rate_unit']),
                         (0.04, 'units/min'))                    # vasopressin per minute
        self.assertEqual(seen['e4']['extra']['so_far'], '200 mL')
        self.assertNotIn('so_far', norepi)                       # a drug: the rate, no total
        self.assertEqual(seen['e5']['extra']['as_started'], '20 mg')
        vent = seen['e6']
        self.assertIsNone(vent['value'])                         # total duration is future
        self.assertNotIn('status', vent['extra'])
        self.assertEqual(vent['extra']['running_for'], '2 h 30 min')
        now = running_now(list(seen.values()))
        self.assertEqual(now['in_place'], ['e6'])
        self.assertTrue(now['vasopressor_load'].startswith(
            'Vasopressor load: 0.18 mcg/kg/min norepinephrine equivalents'))
        self.assertEqual(seen['e1']['extra']['status'], 'Changed')   # ended: as before

    def test_rate_trend_takes_an_ended_and_a_running_row_with_one_start(self):
        # 2026-11-04: a study case crashed /case - sorting (start, None, rate) against
        # (start, end, rate) compares None with a float.
        from label_review_gui import availability
        trend = availability.rate_trend([(100, None, 0.08), (100, 160, 0.05), (40, 100, 0.05)], 180)
        self.assertEqual((trend['rate'], trend['since'], trend['previous']), (0.08, 100.0, 0.05))

    def test_orders_appear_once_their_day_is_over(self):
        # 2026-10-16: the agent's PRESCRIPTIONS rule, now also in the console.
        import pandas as pd
        from icu_gold.orders import visible
        table = pd.DataFrame({"drug": ["Aspirin", "Heparin", "Old drug", "Bag"],
                              "dose": ["81 mg", "5000 UNIT", "1 tab", ""],
                              "route": ["PO", "SC", "PO", "IV"],
                              "start_min": [-100.0, 1340.0, -3000.0, -100.0],
                              "end_min": [5000.0, 5000.0, 2000.0, 5000.0]})
        at = lambda cut: visible(table, cut, is_vehicle=lambda d: d == "Bag")
        self.assertEqual(at(1338)["running"], [])                                 # Aspirin's day ends at 1339
        self.assertEqual([o["drug"] for o in at(1339)["running"]], ["Aspirin"])
        self.assertEqual([o["drug"] for o in at(2779)["running"]], ["Aspirin", "Heparin"])
        self.assertNotIn("Old drug", [o["drug"] for o in at(2779)["on_record"]])  # before the lookback
        self.assertEqual(at(2779)["vehicles"], 1)                                 # a container, not a drug

    def test_labs_move_onto_the_record_clock(self):
        # 2026-10-15: LABEVENTS reads 60 min early for most of the year; one switch at most.
        import math
        from label_review_gui import availability
        original = availability._lab_clock
        availability._lab_clock = lambda: {7: [(-math.inf, 60.0), (1000.0, 0.0)]}
        try:
            self.assertEqual(availability.lab_clock_shift(7, [-300, 999, 1000, 5000]),
                             [60.0, 60.0, 0.0, 0.0])
            self.assertEqual(availability.lab_clock_shift(8, [0]), [0.0])   # not in the table
        finally:
            availability._lab_clock = original


class DrawTests(unittest.TestCase):
    """The Oracle-check sets: balanced draws (icu_gold.study)."""
    def pool(self):
        cells = {'D_short': 16, 'D_long': 1, 'S_short': 27, 'S_long': 28}
        return [{'key': f'{c}/{i}', 'cell': c} for c, n in cells.items() for i in range(n)]

    def test_sets_are_matched_by_outcome_and_reproducible(self):
        from icu_gold import study
        one, two = study.draw_sets(self.pool(), 8, seed=7)
        again = study.draw_sets(self.pool(), 8, seed=7)
        self.assertEqual([p['key'] for p in one], [p['key'] for p in again[0]])
        self.assertEqual((len(one), len(two)), (8, 8))
        self.assertFalse({p['key'] for p in one} & {p['key'] for p in two})
        died = lambda s: sum(p['cell'].startswith('D') for p in s)
        self.assertEqual(died(one), died(two))                 # 4 and 4: D_long borrowed
        for cell in ('S_short', 'S_long'):
            n = [sum(p['cell'] == cell for p in s) for s in (one, two)]
            self.assertLessEqual(abs(n[0] - n[1]), 1)

    def test_spread_takes_interior_points_not_the_ends(self):
        from icu_gold import study
        self.assertEqual(study.spread(list(range(10)), 2), [2, 7])
        self.assertEqual(study.spread(list(range(10)), 3), [1, 5, 8])
        self.assertEqual(study.spread(list(range(10)), 1), [5])


class OracleValidationTests(unittest.TestCase):
    """--oracle-validation: physicians label a drawn set in hindsight, blind to the Oracle."""

    def setUp(self):
        import shutil
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        source = make_run(root / 'source') / 'demo_01'
        self.dir = root / 'ov_t'
        self.dir.mkdir()
        entries = []
        for stay, alias in enumerate(('v01', 'v02', 'v03'), 1):
            shutil.copytree(source, self.dir / alias)
            entries.append({'alias': alias, 'icustay_id': 200 + stay, 'subject_id': stay,
                            'stratum': 'S_short', 'role': 'oracle_validation',
                            'study_window_ids': ['w00300', 'w00270']})
        (self.dir / 'manifest.json').write_text(json.dumps({'patients': entries}))
        (self.dir / 'oracle_validation.json').write_text(json.dumps(
            {'name': 'ov_t', 'seed': 5, 'patients': ['v01', 'v02', 'v03']}))
        self.root = root

    def tearDown(self):
        self.temp.cleanup()

    def console(self, operator='P01'):
        args = args_for(self.root, operator=operator, oracle_validation=self.dir)
        return Console(self.dir, args)

    def test_every_half_hour_of_every_patient_in_time_order(self):
        console = self.console()
        self.assertEqual(len(console.queue), 6)
        for alias in ('v01', 'v02', 'v03'):
            self.assertEqual([w for a, w in console.queue if a == alias], ['w00270', 'w00300'])
        self.assertEqual(console.queue, self.console().queue)          # a restart keeps the order
        orders = {tuple(dict.fromkeys(a for a, _ in self.console(op).queue))
                  for op in ('P01', 'P02', 'P03', 'P04', 'P05')}
        self.assertGreater(len(orders), 1)                              # physicians differ

    def test_the_oracle_never_reaches_the_page_and_progress_does(self):
        console = self.console()
        console.case_payload(0)
        console.submit({'index': 0, 'expected_revision': 0,
                        'review': {'patient_status': {'label': 'stable', 'rationale': 'x'}}})
        payload = console.case_payload(1)
        self.assertNotIn('oracle', payload)
        self.assertNotIn('developer', payload)
        self.assertNotIn('deteriorating', json.dumps({k: v for k, v in payload.items()
                                                      if k not in ('labels', 'definitions')}))
        part = payload['sitting_info']['part']
        self.assertEqual((part['patient'], part['patients'], part['patient_half_hour'],
                          part['patient_half_hours']), (1, 3, 2, 2))
        self.assertEqual(len(payload['sitting_info']['sitting']), 3)
        self.assertEqual(payload['patient']['alias'], 'Patient 1')     # never v01, as the bar says
        self.assertNotIn('"v0', json.dumps(payload['navigation']))

    def test_the_oracles_task_is_quoted_only_from_the_prompt_the_set_was_labelled_with(self):
        """2026-11-11: the first window and How to review quote the Oracle's instructions, word for word."""
        from label_review_gui import session_payload
        from icu_gold import contract
        task = contract.oracle_task()
        whole = ' '.join(contract.PROMPT.split())
        self.assertIn('relative to the provided context', task['sections'][2]['text'])
        for section in task['sections']:
            self.assertIn(' '.join(section['text'].split()), whole, section['key'])
        self.assertIsNone(session_payload(self.console())['oracle_validation']['task'])   # no provenance: none
        for alias in ('v01', 'v02', 'v03'):
            (self.dir / alias / 'annotation_run.json').write_text(json.dumps(
                {'prompt_provenance': {'instructions_sha256': task['instructions_sha256']}}))
        self.assertEqual(session_payload(self.console())['oracle_validation']['task'], task)
        (self.dir / 'v02' / 'annotation_run.json').write_text(json.dumps(
            {'prompt_provenance': {'instructions_sha256': 'another prompt'}}))
        self.assertIsNone(session_payload(self.console())['oracle_validation']['task'])

    def test_answers_are_marked_as_the_oracle_check(self):
        console = self.console()
        console.case_payload(0)
        console.submit({'index': 0, 'expected_revision': 0,
                        'review': {'patient_status': {'label': 'stable', 'rationale': 'x'}}})
        self.assertTrue(console.records_path.name.startswith('oracle_validation_v1_P01_ov_t_'))
        record = json.loads(console.records_path.read_text())
        self.assertEqual((record['task'], record['set']), ('oracle_validation', 'ov_t'))
        self.assertEqual(console.case_payload(0)['sitting_info']['sitting'][0]['done'], 1)

    def test_the_report_scores_each_physician_and_their_consensus(self):
        import subprocess, sys
        files = []
        # the fixture Oracle says w00270 deteriorating, w00300 stable
        answers = {'P01': {'w00270': 'deteriorating', 'w00300': 'stable'},
                   'P02': {'w00270': 'deteriorating', 'w00300': 'improving'},
                   'P03': {'w00270': 'stable', 'w00300': 'stable'}}
        for op, labels in answers.items():
            console = self.console(op)
            for index, (_, wid) in enumerate(console.queue):
                console.case_payload(index)
                console.submit({'index': index, 'expected_revision': 0, 'review': {
                    'patient_status': {'label': labels[wid], 'rationale': 'x'}}})
            files.append(str(console.records_path))
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'summarise_reviews.py'
        out = subprocess.run([sys.executable, str(tool), *files],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn('ORACLE VALIDATION', out)
        self.assertIn('6 half hours', out)
        line = lambda name: next(x for x in out.splitlines() if x.strip().startswith(name))
        self.assertIn('100%', line('P01 vs Oracle'))
        self.assertIn(' 50%', line('P03 vs Oracle'))
        self.assertIn('100%', line('consensus vs Oracle'))   # majority on both half hours
        self.assertIn('P01 vs P02', out)

    def test_half_hours_open_in_time_order_and_answers_can_be_corrected(self):
        console = self.console()
        answer = lambda label, rev=0, i=0: console.submit({'index': i, 'expected_revision': rev,
            'review': {'patient_status': {'label': label, 'rationale': 'x'}}})
        with self.assertRaises(ValueError):
            console.case_payload(1)                      # not before the first is answered
        with self.assertRaises(ValueError):
            answer('stable', i=1)
        console.case_payload(0)
        answer('stable')
        self.assertEqual(console.case_payload(1)['sitting_info']['frontier'], 1)
        # back to the first half hour, and change the answer
        self.assertEqual(console.case_payload(0)['saved_review']['patient_status']['label'], 'stable')
        answer('deteriorating', rev=1)
        lines = [json.loads(x) for x in console.records_path.read_text().splitlines()]
        self.assertEqual([(r['revision'], r['review']['patient_status']['label']) for r in lines],
                         [(1, 'stable'), (2, 'deteriorating')])
        self.assertEqual(console.ov_frontier(), 1)
        first = [seg['first'] for seg in console.case_payload(1)['sitting_info']['sitting']]
        self.assertEqual(first, [0, 2, 4])

    def test_a_developer_sees_the_oracle_goes_anywhere_and_is_never_scored(self):
        import subprocess, sys
        args = args_for(self.root, operator='DEV01', oracle_validation=self.dir, developer=True)
        console = Console(self.dir, args)
        payload = console.case_payload(5)                 # any order
        self.assertEqual(payload['oracle']['patient_status']['label'],
                         {'w00270': 'deteriorating', 'w00300': 'stable'}[console.queue[5][1]])
        self.assertIn('-developer_', console.records_path.name)
        console.submit({'index': 5, 'expected_revision': 0,
                        'review': {'patient_status': {'label': 'stable', 'rationale': 'x'}}})
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'summarise_reviews.py'
        out = subprocess.run([sys.executable, str(tool), str(console.records_path)],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn('1 developer answers left out', out)
        self.assertNotIn('DEV01 vs Oracle', out)

    def view(self, view, operator='P01', **more):
        return Console(self.dir, args_for(self.root, operator=operator, oracle_validation=self.dir,
                                          view=view, **more))

    def test_evidence_picks_out_the_cited_records_and_nothing_the_oracle_said(self):
        console = self.view('evidence')
        payload = console.case_payload(0)
        # both of the Oracle's buckets, in time order; "after" by charted time, not its bucket
        self.assertEqual(payload['support'], {'view': 'evidence', 'cited': ['hr_210', 'note_later'],
                                              'after': ['note_later']})
        self.assertNotIn('oracle', payload)
        wire = json.dumps({k: v for k, v in payload.items() if k not in ('labels', 'definitions')})
        for secret in ('oracle-only', 'Proposed AI explanation', 'deteriorating'):
            self.assertNotIn(secret, wire)
        self.assertIsNone(payload['saved_review'])
        console.submit({'index': 0, 'expected_revision': 0,
                        'review': {'patient_status': {'label': 'stable', 'rationale': ''}}})
        record = json.loads(console.records_path.read_text())
        self.assertEqual((record['view'], record['support_shown']),
                         ('evidence', {'cited': ['hr_210', 'note_later'], 'after': ['note_later']}))
        self.assertNotIn('changed_from_suggestion', record)
        self.assertIn('_ov_t-evidence_', console.records_path.name)

    def test_a_suggestion_shows_label_and_reasoning_and_records_whether_it_was_kept(self):
        import subprocess, sys
        console = self.view('suggestion')
        truth = {'w00270': 'deteriorating', 'w00300': 'stable'}
        support = console.case_payload(0)['support']
        self.assertEqual((support['label'], support['rationale'], support['cited']),
                         (truth[console.queue[0][1]], 'oracle-only-secret', ['hr_210', 'note_later']))
        self.assertEqual(support['domains']['respiratory']['label'], 'stable')
        wire = json.dumps(console.case_payload(0))
        for secret in ('oracle-only-key', 'Proposed AI explanation'):   # never the problem list
            self.assertNotIn(secret, wire)
        for index, (_, wid) in enumerate(console.queue[:2]):
            console.case_payload(index)
            console.submit({'index': index, 'expected_revision': 0, 'review': {'patient_status': {
                'label': truth[wid] if index == 0 else 'improving', 'rationale': ''}}})
        records = [json.loads(x) for x in console.records_path.read_text().splitlines()]
        self.assertEqual([r['changed_from_suggestion'] for r in records], [False, True])
        self.assertEqual(records[1]['support_shown']['label'], truth[console.queue[1][1]])
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'summarise_reviews.py'
        out = subprocess.run([sys.executable, str(tool), str(console.records_path)],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn('ORACLE VALIDATION · suggestion', out)
        self.assertIn('P01 kept the suggestion in 1/2 (50%)', out)

    def test_raw_is_the_blind_check_as_before_and_each_view_keeps_its_own_file(self):
        raw = self.console()
        self.assertNotIn('support', raw.case_payload(0))
        self.assertEqual(raw.view, 'raw')
        self.assertNotIn('-raw', raw.records_path.name)
        names = {raw.records_path.name, self.view('evidence').records_path.name,
                 self.view('suggestion').records_path.name}
        self.assertEqual(len(names), 3)

    def test_a_view_needs_every_half_hour_labelled_except_in_a_preview(self):
        for alias in ('v01', 'v02', 'v03'):
            (self.dir / alias / 'annotation_resolved.json').unlink()
        self.console()                                    # raw needs no label
        with self.assertRaises(ValueError):
            self.view('evidence')
        preview = self.view('suggestion', inspect=True).case_payload(0)
        self.assertEqual(preview['support'], {'view': 'suggestion', 'missing': True})
        self.assertIsNone(preview['saved_review'])

    def test_controls_suggest_the_wrong_label_and_are_scored_as_caught(self):
        import shutil, subprocess, sys
        from icu_gold import study
        agree = self.root / 'agree'
        shutil.copytree(self.dir, agree)
        # a run that disagrees on v03 w00270 takes that half hour out of the candidates
        f = agree / 'v03' / 'annotation_resolved.json'
        data = json.loads(f.read_text())
        next(w for w in data['windows'] if w['window_id'] == 'w00270')['patient_status']['label'] = 'stable'
        f.write_text(json.dumps(data))
        info = study.draw_controls(self.dir, [agree], 0.5, seed=1)
        self.assertEqual(info['candidates'], 5)
        self.assertEqual(len(info['controls']), 3)                   # half of 6, one per patient
        self.assertEqual(len({c['alias'] for c in info['controls']}), 3)
        self.assertNotIn(('v03', 'w00270'), {(c['alias'], c['window_id']) for c in info['controls']})
        with self.assertRaises(FileExistsError):
            study.draw_controls(self.dir, [agree], 0.5, seed=1)
        console = self.view('suggestion', controls=True)
        self.assertIn('-suggestion-controls_', console.records_path.name)
        truth = {'w00270': 'deteriorating', 'w00300': 'stable'}
        for index, (alias, wid) in enumerate(console.queue):
            support = console.case_payload(index)['support']
            control = (alias, wid) in console.controls
            self.assertEqual(support['label'], study.CONTROL_FLIP[truth[wid]] if control else truth[wid])
            self.assertEqual(support['rationale'], 'oracle-only-secret')   # reasoning unchanged
            self.assertEqual(set(support), {'view', 'cited', 'after', 'label', 'rationale', 'domains'})
            console.submit({'index': index, 'expected_revision': 0, 'review': {
                'patient_status': {'label': truth[wid], 'rationale': ''}}})
        records = [json.loads(x) for x in console.records_path.read_text().splitlines()]
        self.assertEqual(sum(r['control'] for r in records), 3)
        self.assertTrue(all(r['changed_from_suggestion'] == r['control'] for r in records))
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'summarise_reviews.py'
        out = subprocess.run([sys.executable, str(tool), str(console.records_path)],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn('P01 caught 3/3 (100%) of the deliberately wrong suggestions', out)
        self.assertIn('3 half hours', out)                             # controls left out
        self.assertIn('P01 kept the suggestion in 3/3', out)

    def test_blind_half_hours_come_without_a_suggestion_where_the_labellers_disagree(self):
        """--blind (2026-12-14): where the Oracle and a second labeller disagree on the binary label,
        the half hour shows the records only - nothing of the Oracle on the wire, nothing preselected - and
        the answer is stamped as blind; the other half hours keep the suggestion. Export and import keep it."""
        import shutil, subprocess, sys
        from icu_gold import study
        second = self.root / 'second'
        shutil.copytree(self.dir, second)
        flips = {('v01', 'w00300'): 'improving',        # stable -> improving: 3 classes only, not disputed
                 ('v02', 'w00300'): 'deteriorating',    # stable -> deteriorating: disputed
                 ('v03', 'w00270'): 'improving'}        # deteriorating -> improving: disputed
        for (alias, wid), label in flips.items():
            f = second / alias / 'annotation_resolved.json'
            data = json.loads(f.read_text())
            next(w for w in data['windows'] if w['window_id'] == wid)['patient_status']['label'] = label
            f.write_text(json.dumps(data))
        info = study.draw_blind_windows(self.dir, second)
        self.assertEqual(info['disputed'], 2)
        self.assertEqual({(w['alias'], w['window_id']) for w in info['windows']},
                         {('v02', 'w00300'), ('v03', 'w00270')})
        text = json.dumps(info['windows'])                              # names half hours, never a label
        for label in ('deteriorating', 'stable', 'improving'):
            self.assertNotIn(label, text)
        with self.assertRaises(FileExistsError):
            study.draw_blind_windows(self.dir, second)
        with self.assertRaises(ValueError):                              # only out of a suggestion
            self.view('evidence', blind=True)
        plain = self.view('suggestion')
        console = self.view('suggestion', blind=True)
        self.assertIn('-suggestion-blind_', console.records_path.name)
        self.assertNotEqual(console.run_id, plain.run_id)
        truth = {'w00270': 'deteriorating', 'w00300': 'stable'}
        for index, (alias, wid) in enumerate(console.queue):
            payload = console.case_payload(index)
            blind = (alias, wid) in console.blind
            if blind:
                self.assertEqual(payload['support'], {'view': 'findings', 'blind': True})   # no key findings in the fixture
                wire = json.dumps({k: v for k, v in payload.items() if k not in ('labels', 'definitions')})
                self.assertNotIn('oracle-only', wire)
            else:
                self.assertEqual(payload['support']['label'], truth[wid])
            console.submit({'index': index, 'expected_revision': 0, 'review': {
                'patient_status': {'label': truth[wid], 'rationale': ''}}})
        records = [json.loads(x) for x in console.records_path.read_text().splitlines()]
        for r in records:
            blind = (r['alias'], r['window_id']) in console.blind
            self.assertEqual(r['blind'], blind)
            self.assertEqual(r['view'], 'findings' if blind else 'suggestion')
            self.assertEqual('changed_from_suggestion' in r, not blind)
            if blind:                                                     # nothing of the Oracle's answer was shown
                self.assertFalse({'label', 'cited', 'after'} & set(r['support_shown']))
            self.assertEqual(r['blind_why'], 'disputed' if blind else None)
        # the e-mailed file: same payloads, and its answers import into the same records
        tools = Path(__file__).resolve().parents[1] / 'tools'
        sys.path.insert(0, str(tools))
        import export_console_html as export
        bundle = export.bundle_for(export.console_for(self.dir, 'P02', 'suggestion', self.root / 'unused',
                                                      blind=True))
        self.assertTrue(bundle['blind'])
        session = bundle['values'][bundle['session']]
        self.assertTrue(session['oracle_validation']['blind'])
        server = self.view('suggestion', operator='P02', blind=True, out=self.root / 'server_b')
        self.assertEqual(bundle['run_id'], server.run_id)
        answers = []
        for index, (alias, wid) in enumerate(server.queue):
            body = {'index': index, 'expected_revision': 0,
                    'review': {'patient_status': {'label': 'stable', 'rationale': ''}}}
            server.submit(body)
            answers.append({'index': index, 'alias': alias, 'window_id': wid, 'revision': 1,
                            'review': body['review'], 'written_at': '2026-12-14T20:00:00Z',
                            'elapsed_seconds_since_open': 9.0})
        file = self.root / 'answers_blind.json'
        file.write_text(json.dumps({'format': 'status_review_html_answers_v1', 'set': 'ov_t', 'operator': 'P02',
                                    'run_id': bundle['run_id'], 'blind': True, 'answers': answers}))
        tool = Path(__file__).resolve().parents[1] / 'bin' / 'import_console_answers.py'
        subprocess.run([sys.executable, str(tool), str(file), '--runs', str(self.root),
                        '--out', str(self.root / 'imported_b')], check=True, capture_output=True)
        ours = [json.loads(x) for x in next((self.root / 'imported_b').glob('*.jsonl')).read_text().splitlines()]
        theirs = [json.loads(x) for x in server.records_path.read_text().splitlines()]
        timing = {'written_at', 'elapsed_seconds_since_open', 'submitted_via', 'html_built_at',
                  'html_exported_at', 'rundir'}
        self.assertEqual([{k: v for k, v in r.items() if k not in timing} for r in ours],
                         [{k: v for k, v in r.items() if k not in timing} for r in theirs])

    def add_time_critical(self):
        """The fixture Oracle as the actions variant answers it: 1C yes on w00270, no on w00300."""
        for alias in ('v01', 'v02', 'v03'):
            f = self.dir / alias / 'annotation_resolved.json'
            data = json.loads(f.read_text())
            for w in data['windows']:
                yes = w['window_id'] == 'w00270'
                w['time_critical'] = {'label': 'yes' if yes else 'no', 'rationale': 'oracle-tc-reason',
                                      'available_evidence_ids': ['map_240'] if yes else [],
                                      'hindsight_or_unknown_availability_ids': []}
                w['recommended_actions'] = [{'rank': 1, 'action': 'Start a vasopressor',
                                             'justification': 'MAP low', 'already_started': False,
                                             'available_evidence_ids': ['map_240'],
                                             'hindsight_or_unknown_availability_ids': []}] if yes else []
            f.write_text(json.dumps(data))

    def test_time_critical_is_a_second_yes_no_question_scored_on_its_own(self):
        import subprocess, sys
        with self.assertRaises(ValueError):                # no 1C labels in the set yet
            self.view('raw', time_critical=True)
        self.add_time_critical()
        raw = self.view('raw', time_critical=True)
        self.assertIn('_ov_t-1c_', raw.records_path.name)
        self.assertNotIn('support', raw.case_payload(0))
        with self.assertRaises(ValueError):                # the second answer is required
            raw.submit({'index': 0, 'expected_revision': 0,
                        'review': {'patient_status': {'label': 'stable', 'rationale': ''}}})
        console = self.view('suggestion', time_critical=True)
        truth = {'w00270': 'yes', 'w00300': 'no'}
        for index, (_, wid) in enumerate(console.queue):
            support = console.case_payload(index)['support']
            self.assertEqual(support['tc']['label'], truth[wid])
            self.assertEqual(support['tc_cited'], ['map_240'] if truth[wid] == 'yes' else [])
            if truth[wid] == 'yes':
                self.assertEqual(support['tc']['actions'][0]['action'], 'Start a vasopressor')
            console.submit({'index': index, 'expected_revision': 0, 'review': {
                'patient_status': {'label': 'stable', 'rationale': ''},
                'time_critical': {'label': 'yes' if index < 4 else 'no', 'rationale': ''}}})
        records = [json.loads(x) for x in console.records_path.read_text().splitlines()]
        self.assertTrue(all(r['time_critical_asked'] for r in records))
        self.assertEqual(sum(not r['tc_changed_from_suggestion'] for r in records),
                         sum(r['review']['time_critical']['label'] == truth[r['window_id']] for r in records))
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'summarise_reviews.py'
        out = subprocess.run([sys.executable, str(tool), str(console.records_path)],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn('1C time-critical intervention (exploratory) · 6 half hours · Oracle says yes in 3', out)
        self.assertIn('kept the 1C suggestion in', out)
        self.assertTrue(any(x.strip().startswith('P01 vs Oracle') for x in out.split('1C time-critical')[1].splitlines()))

    def test_a_view_belongs_to_the_oracle_check(self):
        import subprocess, sys
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'label_review_gui.py'
        done = subprocess.run([sys.executable, str(tool), '--operator', 'P01', '--view', 'evidence',
                               '--no-browser'], capture_output=True, text=True)
        self.assertEqual(done.returncode, 2)
        self.assertIn('--view, --controls, --blind and --time-critical belong to --oracle-validation', done.stderr)

    def add_practice(self):
        """A practice patient from another set, as bin/add_oracle_practice.py writes it."""
        import shutil, subprocess, sys
        other = self.root / 'other'
        source = make_run(other) / 'demo_01'
        manifest = json.loads((other / 'manifest.json').read_text())
        for e in manifest['patients']:
            e['icustay_id'] = 999
        (other / 'manifest.json').write_text(json.dumps(manifest))
        tool = Path(__file__).resolve().parents[1] / 'bin' / 'add_oracle_practice.py'
        subprocess.run([sys.executable, str(tool), str(self.dir), '--from', str(source),
                        '--windows', 'w00270,w00300', '--views', 'suggestion,evidence'],
                       check=True, capture_output=True)

    def test_crossover_blocks_each_patient_both_ways_and_practice_comes_first(self):
        import shutil, subprocess, sys
        # four patients, so the two sets hold two each
        shutil.copytree(self.dir / 'v01', self.dir / 'v04')
        manifest = json.loads((self.dir / 'manifest.json').read_text())
        manifest['patients'].append({**manifest['patients'][0], 'alias': 'v04', 'icustay_id': 204})
        (self.dir / 'manifest.json').write_text(json.dumps(manifest))
        meta = json.loads((self.dir / 'oracle_validation.json').read_text())
        (self.dir / 'oracle_validation.json').write_text(json.dumps(
            {**meta, 'patients': ['v01', 'v02', 'v03', 'v04'], 'readers': ['P01', 'P02', 'P03', 'P04']}))
        self.add_practice()
        sessions = {op: self.view('crossover', operator=op) for op in ('P01', 'P02', 'P03', 'P04')}
        one = sessions['P01']
        # the practice patient first, both screens once, never numbered among the patients
        self.assertEqual([a for a, _ in one.queue[:2]], ['x01', 'x01'])
        self.assertEqual([one.ov_view(k) for k in one.queue[:2]], ['suggestion', 'evidence'])
        first = one.case_payload(0)
        self.assertEqual(first['patient']['alias'], 'Practice patient')
        self.assertTrue(first['sitting_info']['practice'])
        self.assertEqual(first['sitting_info']['part']['patients'], 4)
        for op, c in sessions.items():
            scored = [k for k in c.queue if k[0] != 'x01']
            # two blocks of two patients, one condition each; a patient never changes condition
            views = [c.ov_view(k) for k in scored]
            self.assertEqual(views.count('evidence'), views.count('suggestion'))
            self.assertEqual(len({c.ov_view(k) for k in scored[:4]}), 1)
            self.assertEqual(len({c.ov_view(k) for k in scored[4:]}), 1)
            per = {a: {c.ov_view(k) for k in scored if k[0] == a} for a, _ in scored}
            self.assertTrue(all(len(v) == 1 for v in per.values()))
        # every patient is read both ways, already by the first two readers; everyone starts with
        # the suggestion (2026-11-08), the records-only block always second
        for alias in ('v01', 'v02', 'v03', 'v04'):
            for pair in (('P01', 'P02'), ('P03', 'P04')):
                seen = {sessions[op].ov_view((alias, 'w00270')) for op in pair}
                self.assertEqual(seen, {'evidence', 'suggestion'})
        self.assertEqual([[b['condition'] for b in sessions[op].ov_blocks] for op in sessions],
                         [['suggestion', 'evidence']] * 4)
        self.assertNotEqual(sessions['P01'].ov_blocks[0]['set'], sessions['P02'].ov_blocks[0]['set'])
        self.assertIn('-crossover_', one.records_path.name)
        # block 2's first patient carries the break and the start screen
        b2 = one.ov_blocks[1]['aliases'][0]
        index = next(i for i, k in enumerate(one.queue) if k[0] == b2)
        truth = {'w00270': 'deteriorating', 'w00300': 'stable'}
        files = []
        for op, c in sessions.items():
            for i, key in enumerate(c.queue):
                payload = c.case_payload(i)
                self.assertEqual(payload['support']['view'], c.ov_view(key))
                if c.ov_view(key) == 'evidence':
                    self.assertNotIn('label', payload['support'])
                if op == 'P01' and i == index:
                    part = payload['sitting_info']['part']
                    self.assertEqual((part['block'], part['blocks'], part['block_first']), (2, 2, True))
                    self.assertTrue(any(s['block_break'] for s in payload['sitting_info']['sitting']))
                label = truth[key[1]] if c.ov_view(key) == 'suggestion' else 'improving'
                c.submit({'index': i, 'expected_revision': 0,
                          'review': {'patient_status': {'label': label, 'rationale': ''}}})
            files.append(str(c.records_path))
        records = [json.loads(x) for x in Path(files[0]).read_text().splitlines()]
        self.assertEqual([r['practice'] for r in records[:3]], [True, True, False])
        self.assertEqual({r['session_view'] for r in records}, {'crossover'})
        self.assertEqual({r['block'] for r in records[2:]}, {1, 2})
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'summarise_reviews.py'
        out = subprocess.run([sys.executable, str(tool), *files],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn('ORACLE VALIDATION · evidence', out)
        self.assertIn('ORACLE VALIDATION · suggestion', out)
        self.assertIn('4 practice answers left out', out)       # per view: 8 practice answers in all
        self.assertIn('ANCHORING · --view crossover · 8 half hours read both ways', out)
        self.assertIn('records only 0% · with the suggestion 100% · difference +100%', out)

    def test_the_html_export_serves_what_the_server_serves_and_its_answers_import_as_server_records(self):
        """tools/export_console_html.py (2026-11-08): the e-mailable file. The page's stand-in (review_html/
        shim.js) rebuilds each half hour from the packed values exactly like this; the browser check of every
        half hour of oracle_validation_v3 against the server passed the same day. Here: the packing loses
        nothing, and an answers file replayed by bin/import_console_answers.py gives the server's records."""
        import base64, gzip, re, subprocess, sys
        tools = Path(__file__).resolve().parents[1] / 'tools'
        sys.path.insert(0, str(tools))
        import export_console_html as export
        reference = self.view('crossover', out=self.root / 'server')
        console = export.console_for(self.dir, 'P01', 'crossover', self.root / 'unused')
        bundle = export.bundle_for(console)
        self.assertFalse((self.root / 'unused').exists())                  # exporting writes no review file
        page = export.html_for(bundle)
        self.assertNotIn('src="/app.js"', page)
        self.assertEqual(bundle['return_to'], export.RETURN_TO)                # the all-done window names it
        self.assertIn('html-done', page)
        packed = re.search(r'id="review-bundle">([^<]+)<', page).group(1)
        self.assertEqual(json.loads(gzip.decompress(base64.b64decode(packed))), json.loads(json.dumps(bundle)))
        self.assertNotIn('developer', json.dumps(bundle['values'][bundle['session']]).replace('"developer": false', ''))

        def rebuilt(index):                                             # shim.js casePayload, nothing saved
            out = {k: bundle['values'][r] for k, r in bundle['cases'][index].items()}
            end = out['window']['end_min']
            out['records'] = [{**r, 'known': r.get('t') is not None and r['t'] < end
                               and r.get('a') is not None and r['a'] < end} for r in out['records']]
            out.update(navigation=bundle['navigation'], saved_review=None, revision=0)
            for segment in out['sitting_info']['sitting']:
                segment.pop('alias_key')
            return out
        for index in range(len(reference.queue)):
            reference.ov_check_order = lambda i: None
            self.assertEqual(json.loads(json.dumps(rebuilt(index))),
                             json.loads(json.dumps(reference.case_payload(index))), index)
        # answers from the page, one corrected, replayed into a review file
        server = self.view('crossover', out=self.root / 'server2')
        answers = []
        for index, revision in [(i, 1) for i in range(len(server.queue))] + [(1, 2)]:
            alias, wid = server.queue[index]
            label = ('stable', 'deteriorating')[index % 2] if revision == 1 else 'improving'
            body = {'index': index, 'expected_revision': revision - 1,
                    'review': {'patient_status': {'label': label, 'rationale': ''}}}
            server.submit(body)
            answers.append({'index': index, 'alias': alias, 'window_id': wid, 'revision': revision,
                            'review': body['review'], 'written_at': '2026-11-08T20:00:00Z',
                            'elapsed_seconds_since_open': 12.5})
        file = self.root / 'answers.json'
        file.write_text(json.dumps({'format': 'status_review_html_answers_v1', 'set': 'ov_t', 'operator': 'P01',
                                    'run_id': bundle['run_id'], 'view': 'crossover', 'answers': answers}))
        tool = Path(__file__).resolve().parents[1] / 'bin' / 'import_console_answers.py'
        for _ in range(2):                                               # a second import adds nothing
            subprocess.run([sys.executable, str(tool), str(file), '--runs', str(self.root),
                            '--out', str(self.root / 'imported')], check=True, capture_output=True)
        theirs = [json.loads(x) for x in server.records_path.read_text().splitlines()]
        ours = [json.loads(x) for x in next((self.root / 'imported').glob('*.jsonl')).read_text().splitlines()]
        self.assertEqual(len(ours), len(theirs))
        timing = {'written_at', 'elapsed_seconds_since_open', 'submitted_via', 'html_built_at',
                  'html_exported_at', 'rundir'}
        for mine, theirs_ in zip(ours, theirs):
            self.assertEqual({k: v for k, v in mine.items() if k not in timing},
                             {k: v for k, v in theirs_.items() if k not in timing})
            self.assertEqual(mine['submitted_via'], 'html_export')

    def test_the_draw_leaves_out_every_stay_already_in_a_study(self):
        import shutil
        from icu_gold import study
        runs = self.root / 'runs'
        source = make_run(self.root / 'src0') / 'demo_01'
        pool = runs / 'wave'
        pool.mkdir(parents=True)
        entries = []
        for i, cell in enumerate([c for c in study.CELLS for _ in range(3)]):
            shutil.copytree(source, pool / f'p{i:02d}')
            entries.append({'alias': f'p{i:02d}', 'icustay_id': 300 + i, 'subject_id': i,
                            'stratum': cell})
        (pool / 'manifest.json').write_text(json.dumps({'patients': entries}))
        taken = runs / 'study_x'
        taken.mkdir()
        (taken / 'study.json').write_text('{}')
        (taken / 'manifest.json').write_text(json.dumps({'patients': [
            {'icustay_id': 300, 'role': 'set'}, {'icustay_id': 303, 'role': 'set'},
            {'icustay_id': 306, 'role': 'practice'}]}))
        self.assertEqual(study.used_stays(runs), {300, 303})          # practice may recur
        info = study.build_oracle_validation(runs / 'ov_x', [pool], ['P01', 'P02'], 4, 1, seed=3)
        drawn = {e['icustay_id'] for e in json.loads((runs / 'ov_x' / 'manifest.json')
                                                     .read_text())['patients']}
        self.assertEqual(len(drawn), 4)
        self.assertFalse(drawn & {300, 303})
        self.assertEqual(info['composition'], {c: 1 for c in study.CELLS})
        self.assertTrue(drawn <= study.used_stays(runs))              # the next draw skips them
        with self.assertRaises(FileExistsError):
            study.build_oracle_validation(runs / 'ov_x', [pool], ['P01'], 4, 1, seed=3)
        with self.assertRaises(ValueError):
            study.build_oracle_validation(runs / 'ov_y', [pool], ['P01'], 3, 1, seed=3)


class MilestoneTests(unittest.TestCase):
    """The strip's turning points: facts off the record, never past what the view shows."""

    def rec(self, name, t, **extra):
        self.n = getattr(self, 'n', 0) + 1
        value = extra.pop('value', None)
        group = extra.pop('group', 'drug' if name.startswith('IN ') else 'procedure')
        kind = extra.pop('type', 'measurement')
        return {'id': f'r{self.n}', 't': t, 'a': extra.pop('a', t), 'name': name, 'value': value,
                'group': group, 'type': kind, 'extra': extra, 'date_only': False,
                'description': extra.pop('description', '')}

    def labels(self, records, **kw):
        from icu_gold.milestones import milestones
        return [(m['at_min'], m['label']) for m in milestones(records, **kw)]

    def test_a_running_infusion_is_never_called_off(self):
        # MetaVision stores a running infusion's row when its rate next changes:
        # a last row that says "Changed" hands over to a row not stored yet.
        running = [self.rec('IN Norepinephrine', 60, end=120, status='Changed')]
        self.assertEqual(self.labels(running, horizon=400), [(60, 'Norepi on')])
        stopped = [self.rec('IN Norepinephrine', 60, end=120, status='Stopped')]
        self.assertEqual(self.labels(stopped, horizon=400), [(60, 'Norepi on'), (120, 'Norepi off')])
        # off only once two hours without it have passed before the edge
        self.assertEqual(self.labels(stopped, horizon=200), [(60, 'Norepi on')])

    def test_a_switch_names_the_drug_that_ran_last(self):
        records = [self.rec('IN Norepinephrine', 60, end=120, status='Stopped'),
                   self.rec('IN Vasopressin', 110, end=500, status='FinishedRunning'),
                   self.rec('IN NaCl 0.9%', 700)]
        self.assertEqual(self.labels(records), [(60, 'Norepi on'), (500, 'Vaso off')])

    def test_nothing_past_the_edge_and_nothing_after_death(self):
        records = [self.rec('PROC Bronchoscopy', 100), self.rec('PROC Extubation', 300)]
        self.assertEqual(self.labels(records, horizon=200), [(100, 'Bronchoscopy')])
        self.assertEqual(self.labels(records, death_min=250),
                         [(100, 'Bronchoscopy'), (250, 'Died')])

    def test_a_code_status_charted_twice_within_the_hour_is_one_decision(self):
        records = [self.rec('Code Status', t, value=v, group='other')
                   for t, v in ((10, 'Full code'), (280, 'DNR (do not resuscitate)'),
                                (300, 'DNR / DNI'))]
        from icu_gold.milestones import milestones
        marks = milestones(records)
        self.assertEqual([(m['at_min'], m['label']) for m in marks], [(300, 'DNR/DNI')])
        self.assertIn('was Full code', marks[0]['detail'])

    def test_imaging_names_the_body_part_and_one_trip_is_one_mark(self):
        from icu_gold.milestones import imaging_label, milestones
        for description, label in (('CT HEAD W/O CONTRAST', 'CT head'),
                                   ('CTA CHEST W&W/O C&RECONS, NON-CORONARY', 'CTA chest'),
                                   ('MR HEAD W & W/O CONTRAST', 'MRI head'),
                                   ('BILAT LOWER EXT VEINS', 'US leg veins'),
                                   ('LIVER OR GALLBLADDER US (SINGLE ORGAN)', 'US liver'),
                                   ('CHEST (PORTABLE AP)', None), ('BY SAME PHYSICIAN', None)):
            self.assertEqual(imaging_label(description), label, description)
        trip = [self.rec('Radiology', 100, type='note', group='note',
                         description='CT HEAD W/O CONTRAST'),
                self.rec('Radiology', 130, type='note', group='note',
                         description='CT C-SPINE W/O CONTRAST'),
                self.rec('PROC CT scan', 95)]                 # the same trip, charted again
        marks = milestones(trip)
        self.assertEqual([(m['label'], m['detail']) for m in marks],
                         [('CT head +1', 'CT head, CT C-spine')])

    def test_the_charted_ventilator_stands_in_only_at_an_edge(self):
        # the ventilation row is stored when the run ends: at an edge it is missing
        mode = [self.rec('Ventilator mode', 20, value='CMV/ASSIST/AutoFlow', group='airway')]
        self.assertEqual(self.labels(mode, horizon=300), [(20, 'On ventilator')])
        self.assertEqual(self.labels(mode), [])

    def test_validation_gets_only_marks_from_what_it_may_show(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        run = make_run(root / 'run')
        agents = root / 'agent'
        write_agent_run(agents, 1, 'w00270', 270)
        write_agent_run(agents, 1, 'w00300', 300)
        console = Console(run, args_for(root, validation=True, arm='P', agent_dir=agents))
        data = console.case_payload(0)
        self.assertEqual([m['label'] for m in data['milestones']], ['Norepi on'])
        ids = {r['id'] for r in data['records']}
        self.assertTrue(all(m['at_min'] <= 270 and m['record'] in ids for m in data['milestones']))
        review = Console(run, args_for(root)).case_payload(0)
        self.assertIn('Norepi on', [m['label'] for m in review['milestones']])


class LatestOnlyTests(unittest.TestCase):
    def test_current_means_this_prompt_this_teacher_and_every_window_labelled(self):
        from icu_gold import catalogue, contract
        with tempfile.TemporaryDirectory() as temp:
            run = make_run(Path(temp) / 'run')
            spec = contract.CURRENT_TEACHER

            def mark(prompt, model):
                (run / 'demo_01' / 'annotation_run.json').write_text(json.dumps({
                    'backend': spec['backend'], 'model_requested': model,
                    'reasoning_effort': spec['effort'],
                    'prompt_provenance': {'prompt_version': prompt}}))
                found = catalogue.scan(Path(temp))
                return {p['alias']: p['current'] for r in found for p in r['patients']}

            self.assertEqual(mark(contract.PROMPT_VERSION, spec['model']),
                             {'demo_01': True, 'demo_02': False})
            self.assertFalse(mark(contract.PROMPT_VERSION, 'other-model')['demo_01'])
            self.assertFalse(mark('icu-gold-realicu-1ab-v5', spec['model'])['demo_01'])

    def test_agent_runs_say_whether_they_used_the_current_status_prompt(self):
        from icu_gold import agent_runs
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = make_run(root / 'run')
            manifest = json.loads((run / 'manifest.json').read_text())
            write_agent_run(root / 'a', 1, 'w00270', 270, prompt='status-v3-old')
            write_agent_run(root / 'a', 1, 'w00300', 300,
                            prompt=agent_runs.current_prompt_version())
            found = agent_runs.load(manifest, root / 'a')
            self.assertFalse(found[('demo_01', 'w00270')]['current_prompt'])
            self.assertTrue(found[('demo_01', 'w00300')]['current_prompt'])


class OrientationBriefTests(unittest.TestCase):
    """The brief is the one unverified model narrative shown before labelling."""

    def setUp(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from icu_gold.contract import validate_summary
        self.validate = validate_summary
        self.payload = {"patient_alias": "p01", "icu_duration_min_teacher_only": 1400}
        self.brief = {
            "patient_alias": "p01",
            "one_line": "A 50-year-old woman admitted with intraperitoneal haemorrhage.",
            "course": "Haemoglobin fell from 9.7 to 6.1 g/dL over twelve hours.",
            "turning_points": [{"at_min": 762.0, "what": "Phenylephrine started",
                                "why_it_matters": "First vasoactive support."}],
            "where_to_look": ["serial haemoglobin"],
            "caveats": ["laboratory results carry no release time"],
        }

    def test_clean_brief_passes(self):
        self.assertEqual(self.validate(self.payload, self.brief), [])

    def test_direction_words_are_refused_everywhere(self):
        for field, value in (("course", "The patient was deteriorating overnight."),
                             ("one_line", "A stable postoperative patient."),
                             ("where_to_look", ["signs of worsening perfusion"])):
            brief = dict(self.brief, **{field: value})
            errors = self.validate(self.payload, brief)
            self.assertTrue(any("assesses direction" in e for e in errors), field)

    def test_direction_word_inside_a_turning_point_is_refused(self):
        brief = dict(self.brief, turning_points=[
            {"at_min": 10.0, "what": "Oxygenation worsening", "why_it_matters": "x"}])
        self.assertTrue(any("assesses direction" in e
                            for e in self.validate(self.payload, brief)))

    def test_turning_point_outside_the_stay_is_refused(self):
        brief = dict(self.brief, turning_points=[
            {"at_min": 99999.0, "what": "x", "why_it_matters": "y"}])
        self.assertTrue(any("outside the stay" in e
                            for e in self.validate(self.payload, brief)))


class GroupingTests(unittest.TestCase):
    """One icon per kind of finding depends on this mapping being stable."""

    def setUp(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from icu_gold.grouping import GROUPS, PROBLEM_SUGGESTIONS, group_for
        self.group_for, self.GROUPS = group_for, GROUPS
        self.suggestions = PROBLEM_SUGGESTIONS

    def test_representative_records_land_in_the_expected_group(self):
        cases = {
            ("Heart rate", "CHARTEVENTS:1", "measurement"): "vital",
            ("PEEP", "CHARTEVENTS:2", "measurement"): "airway",
            ("Lactate (Blood)", "LABEVENTS:3", "measurement"): "lab",
            ("IN Norepinephrine", "INPUTEVENTS:4", "measurement"): "drug",
            ("GCS eye opening", "CHARTEVENTS:5", "measurement"): "neuro",
            ("RUL Lung Sounds", "CHARTEVENTS:6", "measurement"): "exam",
            ("PROC Intubation", "PROCEDUREEVENTS:7", "measurement"): "procedure",
            ("CULTURE BLOOD", "MICROBIOLOGY:8", "measurement"): "culture",
            ("OUT Foley", "OUTPUTEVENTS:9", "measurement"): "output",
            ("Physician", "NOTEEVENTS:10", "note"): "note",
            # read with the vitals, drawn on the Record tab (2026-09-24)
            ("Heart rhythm", "CHARTEVENTS:11", "measurement"): "vital",
            ("Ectopy Type 1", "CHARTEVENTS:12", "measurement"): "vital",
            # the neurological number no overview tab showed: full weight, first
            ("Intra Cranial Pressure", "CHARTEVENTS:13", "measurement"): "neuro",
            ("Cerebral Perfusion Pressure", "CHARTEVENTS:14", "measurement"): "neuro",
        }
        for (name, source, kind), expected in cases.items():
            self.assertEqual(self.group_for(name, source, kind), expected, name)
        from icu_gold.grouping import layout_for
        self.assertEqual(layout_for("neuro", "Intra Cranial Pressure")["p"], "icp")
        self.assertEqual(layout_for("neuro", "Intra Cranial Pressure")["pr"], 0)

    def test_a_report_filed_under_a_billing_modifier_is_named_by_its_exam(self):
        from label_review_gui import note_description
        text = ("[**2100-1-1**] 8:00 AM\n MR HEAD W/O CONTRAST; -52 REDUCED SERVICES"
                "                      Clip # [**Clip Number (Radiology) 1**]\n Reason: x")
        self.assertEqual(note_description({"category": "Radiology", "description": "REDUCED SERVICES",
                                           "text": text}), "MR HEAD W/O CONTRAST")
        self.assertEqual(note_description({"category": "Radiology ", "description": "BY SAME PHYSICIAN",
                                           "text": "x\n CT HEAD W/O CONTRAST   Clip # 1"}),
                         "CT HEAD W/O CONTRAST")
        self.assertEqual(note_description({"category": "Radiology", "description": "CHEST (PORTABLE AP)",
                                           "text": text}), "CHEST (PORTABLE AP)")

    def test_every_group_has_a_label_and_an_icon(self):
        for key, (label, icon) in self.GROUPS.items():
            self.assertTrue(label and icon, key)

    def test_unknown_records_fall_back_rather_than_vanish(self):
        self.assertEqual(self.group_for("Something Novel", "CHARTEVENTS:1",
                                        "measurement"), "other")

    def test_a_finding_sits_in_the_same_place_every_time(self):
        # The timeline printed a group in charting-id order, so PEEP led one
        # half hour and came tenth in the next. Order now comes from the name.
        from icu_gold.grouping import layout_for, panels
        rank = lambda g, n: (layout_for(g, n)['pr'], layout_for(g, n)['r'])
        vitals = ['Heart rate', 'ART BP Systolic', 'Oxygen saturation', 'Respiratory rate',
                  'Temperature']
        self.assertEqual(sorted(vitals, key=lambda n: rank('vital', n)), vitals)
        self.assertEqual(layout_for('airway', 'PEEP')['p'], 'settings')
        self.assertLess(rank('airway', 'FiO2'), rank('airway', 'Paw High'))
        muted = {t['key'] for t in panels('airway') if t['muted']}
        self.assertEqual(muted, {'alarms', 'equipment'})
        self.assertEqual(layout_for('lab', 'pH (Blood)')['p'], 'gas')
        self.assertEqual(layout_for('lab', 'Potassium (Blood)')['p'], 'chem')
        # the three parts of one pressure reading share a combo key
        self.assertEqual({layout_for('vital', n)['c'] for n in
                          ('ART BP Systolic', 'ART BP Diastolic', 'ART BP mean')},
                         {'abp.s', 'abp.d', 'abp.m'})
        # unlisted names are still shown, last, in a panel that exists
        for group in ('vital', 'airway', 'neuro', 'exam', 'lab', 'output', 'other', 'drug'):
            place = layout_for(group, 'Something Novel')
            self.assertEqual(place['r'], 999)
            self.assertEqual(panels(group)[place['pr']]['key'], place['p'])

    def test_settings_named_setting_are_not_airway(self):
        # "ett" (endotracheal tube) used to match "setting"
        for name in ('Intra Aortic Ballon Pump Setting', 'Temporary Atrial Sens Setting mV'):
            self.assertEqual(self.group_for(name, 'CHARTEVENTS:1', 'measurement'), 'exam')
        self.assertEqual(self.group_for('ETT Size (ID)', 'CHARTEVENTS:1', 'measurement'), 'airway')
        self.assertEqual(self.group_for('Richmond-RAS Scale', 'CHARTEVENTS:1', 'measurement'), 'neuro')
        self.assertEqual(self.group_for('Blood glucose', 'CHARTEVENTS:1', 'measurement'), 'vital')

    def test_suggestions_are_unique_across_domains(self):
        flat = [s for items in self.suggestions.values() for s in items]
        self.assertEqual(len(flat), len(set(flat)))



class LabDisplayTests(unittest.TestCase):
    """Units as used in German ICUs and the blood gas's specimen (icu_gold.lab_display, 2026-11-17)."""

    def setUp(self):
        from icu_gold import lab_display
        from icu_gold.grouping import layout_for
        self.ld, self.layout = lab_display, layout_for

    def lab(self, rid, name, value, unit, t=60.0, **extra):
        return {'id': rid, 't': t, 'a': t + 30, 'name': name, 'value': value, 'unit': unit, 'type': 'measurement',
                'source': f'LABEVENTS:{rid}', 'group': 'lab', 'layout': self.layout('lab', name), 'extra': extra}

    def test_calcium_magnesium_phosphate_in_mmol_with_their_ranges(self):
        self.assertEqual(self.ld.to_shown('Calcium, Total (Blood)', 8.1, 'mg/dL', [8.4, 10.3]),
                         (2.02, 'mmol/L', [2.1, 2.57], '8.1 mg/dL'))
        self.assertEqual(self.ld.to_shown('Magnesium (Blood)', 1.9, 'mg/dL')[:2], (0.78, 'mmol/L'))
        self.assertEqual(self.ld.to_shown('Phosphate (Blood)', 3.6, 'mg/dL')[:2], (1.16, 'mmol/L'))
        self.assertEqual(self.ld.to_shown('Albumin (Blood)', 3.2, 'g/dL')[:2], (32, 'g/L'))
        self.assertEqual(self.ld.to_shown('Fibrinogen, Functional (Blood)', 220.0, 'mg/dL')[:2], (2.2, 'g/L'))

    def test_meq_is_relabelled_and_the_rest_left_as_charted(self):
        self.assertEqual(self.ld.to_shown('Potassium, Whole Blood (Blood)', 4.3, 'mEq/L', [3.3, 5.1]),
                         (4.3, 'mmol/L', [3.3, 5.1], None))
        for name, value, unit in (('Free Calcium (Blood)', 1.21, 'mmol/L'), ('Glucose (Blood)', 95.0, 'mg/dL'),
                                  ('Creatinine (Blood)', 0.7, 'mg/dL'), ('Hemoglobin (Blood)', 11.1, 'g/dL'),
                                  ('Calcium, Total (Blood)', '<5.0', 'mg/dL')):
            self.assertEqual(self.ld.to_shown(name, value, unit), (value, unit, None, None), name)

    def test_converting_never_touches_a_shared_reference_list(self):
        shared = [8.4, 10.3]
        records = [self.lab('e1', 'Calcium, Total (Blood)', 8.1, 'mg/dL', ref=shared),
                   self.lab('e2', 'Calcium, Total (Blood)', 9.0, 'mg/dL', ref=shared)]
        self.ld.convert_units(records)
        self.assertEqual(shared, [8.4, 10.3])
        self.assertEqual([r['extra']['ref'] for r in records], [[2.1, 2.57], [2.1, 2.57]])

    def test_a_reported_specimen_is_named_and_carried_by_its_draw(self):
        records = [self.lab('e1', 'Specimen Type (Blood)', 'VEN.', None), self.lab('e2', 'pO2 (Blood)', 40.0, 'mm Hg'),
                   self.lab('e3', 'pH (Blood)', 7.31, 'units'), self.lab('e4', 'pO2 (Blood)', 95.0, 'mm Hg', t=200.0)]
        self.assertEqual(self.ld.add_specimens(records, 31_000_000), [])
        self.assertEqual(records[0]['value'], 'venous')
        self.assertEqual([r['extra'].get('specimen') for r in records[1:]], ['venous', 'venous', None])

    def test_the_chart_copies_decide_and_a_tie_names_nothing(self):
        draw = [self.lab('e1', 'pH (Blood)', 7.31, 'units'), self.lab('e2', 'pO2 (Blood)', 40.0, 'mm Hg')]
        venous = {(60, 7.31): {'venous'}, (60, 40.0): {'venous'}}
        self.assertEqual(self.ld._vote(draw, venous), 'venous')
        self.assertEqual(self.ld._vote(draw, {(120, 7.31): {'arterial'}}), 'arterial')      # the lab's hour lag
        self.assertIsNone(self.ld._vote(draw, {(60, 7.31): {'arterial'}, (60, 40.0): {'venous'}}))
        self.assertEqual(self.ld._vote(draw, {(60, 7.31): {'venous'}, (60, 40.0): {'mixed venous'}}), 'mixed venous')


if __name__=='__main__':unittest.main(verbosity=2)
