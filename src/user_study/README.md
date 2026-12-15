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

Page 0 displays the supplied Word document. `participant_materials.json` preserves its text blocks, source hash, data-handling table, and 11 consent statements. The only authorized wording change replaces `information sheet dated 2026/12/05` with `information sheet above` in the consent statement. There is no approval lock in the application. The researcher controls when recruitment starts.

After final submission, the application confirms the database write before showing completion. The saved response includes the participant answers, a random response ID, UTC submission time, and a snapshot of the exact prepared claims, actions, original knowledge, and source hashes. It does not include a Prolific ID, name, or email address. Consent refusal, the exclusion attitude, and a failed attention check lead to a separate exit URL. The same browser tab retains the exit state across refresh and Back.
