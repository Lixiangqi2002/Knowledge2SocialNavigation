"""Render all release groups and save only to an in-memory mock (never Supabase)."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from streamlit.testing.v1 import AppTest
import streamlit as st
from user_study.maintained_catalog import DATA_ROOT
from user_study.release_catalog import read_catalog
from user_study.storage import StoredResponse

APP = Path(__file__).resolve().parents[1] / 'src/user_study/app.py'
PAGES = ('1. Review', '2. User Answer', '3. Space and robot action',
         '4. Claims and instructions', '5. Compare related images')


def audit(output: Path, limit: int | None = None, group_ids: list[str] | None = None):
    catalog = read_catalog(DATA_ROOT / 'manifest.json')
    if group_ids and set(group_ids) - {g['group_id'] for g in catalog['groups']}:
        raise ValueError('A requested audit group is outside the release manifest')
    report = {'manifest_sha256': catalog['manifest_sha256'], 'production_writes': 0,
              'scope': 'Actual Streamlit AppTest render; final saves intercepted in memory', 'groups': []}
    started = time.monotonic()
    with patch('user_study.storage.storage_backend', return_value='supabase'), \
         patch('user_study.storage.storage_is_ready', return_value=True), \
         patch('user_study.storage.save_progress', return_value=StoredResponse('isolated-audit', '{}', 'supabase')), \
         patch('user_study.storage._write_to_supabase', side_effect=AssertionError('Production writes forbidden')), \
         patch('user_study.private_dataset.hf_hub_download', side_effect=AssertionError('Offline audit')), \
         patch('user_study.comparison_assignment.assign_comparisons', side_effect=AssertionError('Manifest is authoritative')), \
         patch('user_study.storage.save_response', return_value=StoredResponse('isolated-audit', '{}', 'supabase')) as save:
        selected = [g for g in catalog['groups'] if not group_ids or g['group_id'] in group_ids]
        for entry in selected[:limit]:
            gid, baseline = entry['group_id'], entry['baseline_source_id']
            result = {'group_id': gid, 'baseline': baseline}
            try:
                app = AppTest.from_file(str(APP), default_timeout=60)
                app.query_params.update(scene=gid.split('/')[1], image=baseline, designer='1')
                app.run()
                assert not app.exception and not app.error, str(app.exception or app.error)
                assert app.title[0].value == 'Start here'
                assert len(app.sidebar.selectbox[0].options) == 218
                for page in PAGES:
                    app.sidebar.selectbox[1].select(page).run()
                    assert not app.exception and not app.error, (page, str(app.exception or app.error))
                assert len(app.text_area) == 4 * len(entry['counterfactuals'])
                assert app.session_state.answers['comparison_assignment']['selected_ids'] == [c['id'] for c in entry['counterfactuals']]
                for widget in app.text_area:
                    if str(widget.key).endswith('_description'):
                        assert widget.value and len(widget.value.split()) > 0
                        # Keep an intentionally >25-word edit to prove paragraphs are unrestricted.
                        widget.set_value(widget.value + ' The description has been reviewed for this isolated test.')
                    else:
                        widget.set_value('No change')
                app.radio[0].set_value('Not sure')
                app.query_params.pop('designer')
                app.session_state.page_zero_complete = True
                app.session_state.consent_record = {'agreed': True, 'recorded_at_utc': '2026-12-21T00:00:00+00:00'}
                app.session_state.pending_response_id = 'isolated-audit'
                before = save.call_count
                next(b for b in app.button if b.label == 'Save and finish').click().run()
                assert not app.exception and not app.error, str(app.exception or app.error)
                assert save.call_count == before + 1 and app.query_params['exit'] == 'completed'
                payload = save.call_args.args[0]
                cf = payload['answers']['counterfactual_scene_reviews']
                assert list(cf) == [c['id'] for c in entry['counterfactuals']]
                for item in cf.values():
                    desc = item['description']
                    assert desc['changed'] and 0 < desc['modification_ratio'] <= 1
                    assert desc['source_field_ids'] and desc['source_fields']
                assert len(payload['prepared_materials']['claims']['knowledge_items']) == 6
                assert len(payload['prepared_materials']['instructions']['instructions']) == 6
                if gid == 'hospital/hospital_153':
                    assert cf['C2_A1']['description']['visual_provenance']['post_edit_review']
                result.update(status='passed', rendered_pages=6, saved=True,
                              cf_ids=list(cf), payload_sha256=hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest())
                del app
            except Exception as exc:
                result.update(status='failed', error=repr(exc))
            report['groups'].append(result)
            report['elapsed_seconds'] = round(time.monotonic() - started, 2)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2) + '\n')
            count = len(report['groups'])
            if count % 10 == 0 or result['status'] == 'failed':
                print(count, gid, result['status'], round(time.monotonic()-started,1), flush=True)
            if count % 10 == 0:
                st.cache_data.clear()
                gc.collect()
    failed = [g for g in report['groups'] if g['status'] != 'passed']
    print(f"PASS={len(report['groups'])-len(failed)} FAIL={len(failed)} {output}")
    return 1 if failed else 0

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('.cache/release_acceptance.json'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--group', action='append', help='Repeat to run named release groups only')
    args = parser.parse_args()
    raise SystemExit(audit(args.output, args.limit, args.group))
