# Know2SocNav questionnaire

Run one Streamlit application with image-specific offline materials.

```bash
.venv/bin/streamlit run src/user_study/app.py
```

Open `http://localhost:8501/?designer=1&scene=campus_001&image=C1_A2` to inspect the image menu and pages 0–6. Designer mode allows navigation without answering questions and does not save a response. Omit `designer=1` for participant mode. Participant mode requires consent, the attitude question, and all required answers. No link without an image selection opens the retired B0 sample.

The six questionnaire pages keep the 8501 question layout. Page 4 reads six claims from `<image>.knowledge_claims.json`. Page 5 reads six actions and explanations from `<image>.knowledge_instructions.json`. The three action types are motion, communication, and coordination. Claims and explanations link to the original retrieved knowledge. The app checks the source hashes before displaying them. Participant edits do not call a model or a retrieval service.

The local `data/knowledge_graph_image_generation` is a symbolic link to the sole writable dataset at `/data/code/Know2SocNav/data/knowledge_graph_image_generation`. Cloud deployments read the private Hugging Face dataset `SelinaXiangqi/knowledge-to-social-navigation-assets`. Keep `HF_TOKEN` and database credentials in Streamlit Secrets. Do not put them in Git.

Upload and verify all 13 material types for all 1,151 images:

```bash
.venv/bin/python scripts/sync_private_dataset.py --upload --verify
.venv/bin/python scripts/audit_offline_inputs.py
```

Page 0 shows a short overview, an optional full-sheet PDF download, and a collapsed full-text view. It keeps all 11 consent statements. `participant_materials.json` and `participant_information.md` preserve the Word extraction; `participant_privacy.py` applies the authorized Prolific-ID disclosure. The full online sheet and PDF use the same effective text. Build the static PDF with `python scripts/build_information_pdf.py` (ReportLab is needed only to build it). Its metadata binds the PDF to the exact full-text hash. New consent records store the summary version and summary, full-text, and PDF hashes. Downloading or expanding the full sheet is not required to continue. There is no recruitment lock in the application; the researcher controls recruitment and confirms the wording against the ethics materials.

After final submission, the application confirms the database write before showing completion. The saved response includes participant answers, the disclosed Prolific ID when supplied, a random response ID, timestamps, and the exact prepared claims, actions, original knowledge, and source hashes. Each consenting session writes its own table. The app does not ask for a name or email address. Consent refusal, the exclusion attitude, and a failed attention check lead to a separate exit URL. The same browser tab retains the exit state across refresh and Back.

The researcher requests final submission (`Save and finish`) as the study withdrawal deadline. The summary, full sheet, and consent state this rule consistently. This is not a claim that the saved answer is untraceable, and it does not change the PID storage design. The full sheet preserves applicable data-protection rights. The researcher must confirm this cutoff with the supervisor/ethics review before recruitment; the application does not establish ethics approval.
