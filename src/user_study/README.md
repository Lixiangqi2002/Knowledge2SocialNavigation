# Know2SocNav questionnaire

Run the maintained application:

```bash
.venv/bin/streamlit run src/user_study/app.py
```

Production: https://knowledge-to-social-navigation.streamlit.app/

Designer: https://knowledge-to-social-navigation.streamlit.app/?designer=1&scene=hospital_031&image=B0

Designer mode starts with the information sheet and consent. Its Image menu contains exactly 218 main questionnaires in release order. It permits page navigation without answers and does not save participant responses. Participant mode requires the existing consent, attitude, attention checks and required answers. Individual CF links and retired image links are rejected, including in designer mode. Existing single-group links remain valid. Fixed two-group participant bundles are described below; there is no dynamic allocation.

## Fixed release

The local source defaults to `/data/dataset/Know2SocNav`. Set `KNOW2SOCNAV_MAINTAINED_DATA` only for an isolated local copy. The application reads `manifest.json`, never generation history or directory scans, to determine entries and comparisons. `group_id` identifies the folder; `baseline_source_id` identifies the actual main stem. Hospital 162 A and B are separate. The release has 218 main questionnaires, 620 image comparisons and 33 task comparisons: 838 RGB images and 9,656 files including README and manifest. Campus 060 has two comparisons in the recorded order; other groups have three. No dynamic selection, sorting or fill-up is allowed. Previous database comparison assignments cannot override the manifest.

Cloud reads the original private HF dataset `SelinaXiangqi/knowledge-to-social-navigation-assets`. `release_catalog.DEFAULT_REVISION` pins the verified release commit. An optional `HF_DATASET_REVISION` setting must also be an immutable 40-character commit. Manifest and all group files use the same revision. Cache keys include revision, manifest hash and group entry. Image and group caches have bounded entry counts. Saved responses include the dataset revision and exact claims/instructions file hashes. HF and database secrets stay outside Git.

Pages 1–3 keep the original independent-response flow. The adapter reads `joint_batch_proposal.proposal` (scene, people now/next, social groups and retrieval groups), plus `scene_proposal.robot_task`. It checks RGB, review, mapping and proposal hashes. The merged claims/instructions page reads exactly K1–K6 and I1–I6. It retains canonical knowledge text and source records, including shallow retrieval additions. `supporting_claim_ids` and `conflicting_claim_ids` remain independent; empty arrays are valid. The app never infers claim support from shared knowledge. Participant claim choices remain independent, and model links, explanations and references are not displayed.

The final comparison page remains stage 8; there are no new pages. It follows each group's recorded CF order. Image comparisons show one numbered RGB. Task comparisons reuse the main RGB and show the old/new tasks without repeating the image. Each CF has an editable English paragraph assembled offline from its own P-P, with person IDs and uncertainty retained. Task comparisons reuse main-image P-P. Descriptions have no 25-word cap or accuracy rating. Each card retains the three existing short answers, each capped at 25 words; “No change” is allowed. Widget keys include group, main and CF IDs. Participant links cannot change groups within an active tab.

Each description record saves original and edited text, exact `changed`, paragraph version, source hashes, all background fields, actual selected source field IDs, and visual correction provenance (including `post_edit_review`). The edit ratio is case-sensitive token Levenshtein distance divided by the larger token count. Tokens are person IDs, Unicode words with optional apostrophes, and punctuation. Insertions, deletions and substitutions each cost one. Whitespace is ignored for this ratio. Thus whitespace-only edits can have `changed=true` and ratio zero. Both empty texts produce ratio zero. No online model is called.

## Verification and synchronization

```bash
# Read-only preflight; does not upload.
.venv/bin/python scripts/sync_private_dataset.py
# Verify an immutable HF revision against all local release files.
.venv/bin/python scripts/sync_private_dataset.py --verify --revision <commit-sha>
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -q
# Actual Streamlit render of all 218 groups and isolated final-save checks.
PYTHONPATH=src .venv/bin/python scripts/audit_release_questionnaire.py
```

The sync script selects only manifest-listed release files. `--upload` is an explicit separate action; its destination stays private. The acceptance script intercepts storage in memory, forbids production database writes and historical comparison assignment, and writes only `.cache/release_acceptance.json`. Tests cover all six rendered screens (consent plus five body pages), edited description payloads and fixed CF order. They do not create production participant data. Browser and cloud acceptance remain separate from offline verification.

## Consent and storage

Page 0 keeps the shared-space introduction, short information overview, optional collapsed full sheet and all 11 consent statements. The privacy notice, Prolific-ID disclosure and 24-hour withdrawal period remain unchanged. Each consenting response writes its own database table through the existing restricted server function. No schema or historical answer migrations are performed. Final completion appears only after confirmed storage. The four terminal outcomes retain their existing Prolific codes. A same-tab refresh/Back retains the terminal outcome. Designer completion does not write a response.

## Fixed two-image bundles

`?bundle=P001` through `?bundle=P218` use the frozen A/C/E HYPERLINK formula order from Questionnaire_218.xlsx. They are study slots, independent of PROLIFIC_PID. `participant_bundles.json` includes the source workbook SHA-256. Regenerate only with an explicitly approved workbook using `scripts/import_questionnaire_bundles.py`; it validates every pair against the release manifest. No pairs are generated or reassigned at runtime.

Designer Manual offers Image (the existing 218 single-group links) and Participant ID (218 paired entries). Bundle previews have exactly 11 page choices: one information/consent screen and two copies of the unchanged five-page body. Use `?bundle=P001&designer=1` to preview. Ordinary bundle links show consent and the attitude gate only once. The first group saves an in-progress checkpoint and continues to image 2; only the second finishes and shows the completion exit. Each group has isolated widget/answer state. First-group data is archived under `completed_rounds`; current-group data remains under the existing answer fields. Every checkpoint includes bundle ID, source mapping hash, fixed assigned pair and round number. Both rounds use the same response ID/table, revisions and existing Prolific-ID privacy rules. A failed first-group write retries the exact same payload before advancing. Second-group attention failure preserves the first group's archived data.

A link works without Prolific placeholders. To record a Prolific ID, use `?bundle=P001&PROLIFIC_PID={{%PROLIFIC_PID%}}`. Existing STUDY_ID/SESSION_ID URL parameters remain accepted but are not stored, as before. No Prolific configuration or production participant record is modified by tests.
