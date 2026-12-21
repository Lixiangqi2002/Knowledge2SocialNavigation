from pathlib import Path
import unittest,sys,json
from unittest.mock import patch
from collections import Counter
from streamlit.testing.v1 import AppTest
from user_study.bundles import bundle_catalog,bundle_for
from user_study.storage import StoredResponse,ResponseStorageError
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from import_questionnaire_bundles import extract
APP=ROOT/'src/user_study/app.py'
XLS=Path('/home/selina-xiangqi/Documents/ChatGPT/selina iros 2028/outputs/01a288c2-f7f3-7db2-bf77-dc80f88e918c/Questionnaire_218.xlsx')

class BundleTests(unittest.TestCase):
 def test_exact_excel_mapping(self):
  self.assertEqual(bundle_catalog(),extract(XLS))
  counts=Counter(r['group_id'] for b in bundle_catalog()['bundles'] for r in b['rounds'])
  self.assertEqual(len(counts),218);self.assertEqual(set(counts.values()),{2})
  with self.assertRaises(ValueError):bundle_for('P219')
 def test_two_rounds_one_storage_record_and_only_final_exit(self):
  with patch('user_study.storage.storage_backend',return_value='supabase'),patch('user_study.storage.storage_is_ready',return_value=True),patch('user_study.storage.save_progress',return_value=StoredResponse('bundle-response','{}','supabase')) as progress,patch('user_study.storage.save_response',return_value=StoredResponse('bundle-response','{}','supabase')) as final:
   app=AppTest.from_file(str(APP),default_timeout=60);app.query_params.update(bundle='P001',designer='1');app.run();self.assertFalse(app.exception);self.assertFalse(app.error)
   self.assertEqual(len(app.sidebar.selectbox[0].options),218)
   self.assertEqual(len(app.sidebar.selectbox[1].options),11)
   self.assertEqual(app.title[0].value,'Start here')
   app.sidebar.selectbox[1].select('Image 1 · 5. Compare related images').run()
   for x in app.text_area:
    if not x.key.endswith('_description'):x.set_value('No change')
   app.radio[-1].set_value('Not sure')
   app.query_params.pop('designer');app.session_state.page_zero_complete=True
   app.session_state.consent_record={'agreed':True,'recorded_at_utc':'2026-12-23T00:00:00+00:00'}
   app.session_state.pending_response_id='bundle-response'
   progress.side_effect=[ResponseStorageError('isolated failure'),StoredResponse('bundle-response','{}','supabase')]
   next(b for b in app.button if b.label.startswith('Save and ')).click().run()
   self.assertEqual(app.session_state.bundle_round,0)
   self.assertNotIn('exit',app.query_params)
   next(b for b in app.button if b.label.startswith('Save and ')).click().run()
   self.assertEqual(progress.call_args_list[-1].args[0],progress.call_args_list[-2].args[0])
   progress.side_effect=None
   self.assertFalse(app.exception);self.assertFalse(app.error)
   self.assertNotIn('exit',app.query_params);final.assert_not_called()
   self.assertEqual(app.session_state.bundle_round,1)
   self.assertEqual(app.session_state.active_group,'hospital/hospital_136')
   self.assertEqual(len(app.session_state.bundle_completed),1)
   self.assertEqual(app.session_state.questionnaire_stage,0)
   self.assertEqual(progress.call_args.kwargs['status'],'in_progress')
   first=progress.call_args.args[0];self.assertEqual(first['bundle_id'],'P001');self.assertEqual(first['group_id'],'campus/campus_019')
   app.session_state.questionnaire_stage=8;app.run()
   for x in app.text_area:
    if not x.key.endswith('_description'):x.set_value('No change')
   app.radio[-1].set_value('Not sure')
   next(b for b in app.button if b.label.startswith('Save and ')).click().run()
   self.assertFalse(app.exception);self.assertEqual(app.query_params.get('exit'),'completed')
   self.assertEqual(final.call_count,1);payload=final.call_args.args[0]
   self.assertEqual(payload['round_number'],2);self.assertEqual(payload['group_id'],'hospital/hospital_136')
   self.assertEqual(payload['completed_rounds'][0]['group_id'],'campus/campus_019')
   self.assertEqual(final.call_args.kwargs['response_id'],'bundle-response')
   self.assertNotEqual(payload['answers'],payload['completed_rounds'][0]['answers'])
 def test_designer_second_round_and_invalid_bundle(self):
  with patch('user_study.storage.save_progress',side_effect=AssertionError('No writes')),patch('user_study.storage.save_response',side_effect=AssertionError('No writes')):
   a=AppTest.from_file(str(APP),default_timeout=60);a.query_params.update(bundle='P218',designer='1');a.run()
   labels=a.sidebar.selectbox[1].options[:]
   for label in labels:
    a.sidebar.selectbox[1].select(label).run()
    self.assertFalse(a.exception);self.assertFalse(a.error)
   a.sidebar.selectbox[1].select('Image 2 · 4. Claims and instructions').run()
   self.assertFalse(a.exception);self.assertFalse(a.error)
   self.assertEqual(a.session_state.active_group,bundle_for('P218')['rounds'][1]['group_id'])
   a.sidebar.selectbox[1].select('Information sheet and consent').run();self.assertEqual(a.title[0].value,'Start here')
  a=AppTest.from_file(str(APP));a.query_params['bundle']='P219';a.run();self.assertTrue(a.error)
 def test_normal_bundle_opens_consent_and_records_pid_separately(self):
  with patch('user_study.storage.storage_backend',return_value='supabase'),patch('user_study.storage.storage_is_ready',return_value=True),patch('user_study.storage.save_progress',return_value=StoredResponse('normal-bundle','{}','supabase')) as saved:
   a=AppTest.from_file(str(APP),default_timeout=60);a.query_params.update(bundle='P001',PROLIFIC_PID='abcdef0123456789abcdef01');a.run()
   self.assertFalse(a.exception);self.assertEqual(a.title[0].value,'Start here');self.assertEqual(len(a.sidebar.selectbox),0)
   a.radio[0].set_value('Yes').run();a.button(key='confirm_consent').click().run()
   self.assertFalse(a.exception)
   record=saved.call_args.args[0];self.assertEqual(record['bundle_id'],'P001');self.assertEqual(record['prolific_pid'],'abcdef0123456789abcdef01')
   self.assertEqual(record['round_number'],1);self.assertTrue(a.radio[0].label.startswith('How do you feel'))
