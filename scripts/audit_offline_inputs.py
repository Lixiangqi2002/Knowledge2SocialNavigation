"""Read-only hash and adapter audit of the complete formal release."""
from collections import Counter
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from user_study.dataset_study import build_dataset_study
from user_study.maintained_catalog import DATA_ROOT
from user_study.release_catalog import read_catalog, asset_paths


def main():
    catalog = read_catalog(DATA_ROOT / 'manifest.json')
    counts, errors = Counter(), []
    for relative in asset_paths(catalog):
        if not (DATA_ROOT / relative).is_file():
            errors.append(f'Missing {relative}')
    for group in catalog['groups']:
        gid = group['group_id']
        ids = [group['baseline_source_id']] + [x['id'] for x in group['counterfactuals'] if x['type'] == 'image']
        try:
            study = build_dataset_study(gid, ids, lambda stem, suffix: DATA_ROOT / gid / (stem + suffix),
                                        group, catalog['manifest_sha256'])
            counts['groups'] += 1
            counts['RGB_images'] += len(ids)
            counts['task_only'] += len(study['task_counterfactuals'])
            counts['comparisons'] += len(study['comparison_ids'])
            counts['claims'] += 6
            counts['instructions'] += 6
            for stem in ids:
                scene = study['scenes'][stem]
                for person in scene['person_ids']:
                    if not study['vlm_proposals'][stem][person]['perception']:
                        errors.append(f'{gid}/{stem}/{person}: missing current activity')
        except Exception as exc:
            errors.append(f'{gid}: {exc}')
    print(json.dumps({'manifest_sha256': catalog['manifest_sha256'], 'files': len(asset_paths(catalog)),
                      'counts': counts, 'failed': len(errors), 'errors': errors}, indent=2))
    raise SystemExit(bool(errors or counts['groups'] != 218))

if __name__ == '__main__':
    main()
