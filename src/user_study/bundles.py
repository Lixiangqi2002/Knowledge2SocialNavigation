"""Immutable study slots, independent from a person's private Prolific ID."""
import json
from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=1)
def bundle_catalog():
    return json.loads(Path(__file__).with_name('participant_bundles.json').read_text())

def bundle_for(bundle_id):
    for bundle in bundle_catalog()['bundles']:
        if bundle['bundle_id']==bundle_id:
            return bundle
    raise ValueError('Invalid participant bundle link.')

def bundle_metadata(bundle_id, round_index, completed):
    return {'bundle_id':bundle_id,'bundle_mapping_sha256':bundle_catalog()['source_sha256'],
            'round_number':round_index+1,'assigned_rounds':bundle_for(bundle_id)['rounds'],
            'completed_rounds':completed}
