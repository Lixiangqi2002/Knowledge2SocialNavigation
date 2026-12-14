# Know2SocNav questionnaire

This repository contains the Streamlit questionnaire. The app uses prepared image descriptions, field groups, retrieval records, claims, and actions. It does not call a model or a retrieval service while a participant answers.

The public deployment currently offers **B0 only**. The other 1,167 maintained images are not included in the public repository. Do not present this deployment as a complete 1,168-image study.

The study data has one writable source: `/data/code/Know2SocNav/data/knowledge_graph_image_generation/`. For local work, `data/knowledge_graph_image_generation` is a Git-ignored symbolic link to that source. Do not copy or edit a second dataset here. Each image has a PNG file, an `image_generation.json` file, and an `image_information.json` file. The last file holds the Luna proposal and the retrieved knowledge records. Page 4 and page 5 also require `questionnaire_offline` in that file. The B0 sample uses the validated pilot files in `src/user_study/sample_data/`.

Run the app locally:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run src/user_study/app.py
```

Set `KNOW2SOCNAV_DESIGNER_MODE=1` to inspect pages without submitting a participant response. Local development saves responses under `data/user_study/responses/`, which is ignored by Git.

For a public B0 deployment, use Streamlit Community Cloud with entry point `src/user_study/app.py` and set these values in the Cloud app's **Secrets** editor (not in Git):

```toml
KNOW2SOCNAV_PUBLIC_B0 = "1"
KNOW2SOCNAV_STORAGE_BACKEND = "supabase"
KNOW2SOCNAV_SUPABASE_URL = "https://cdomkrkjknipqepskdkf.supabase.co"
KNOW2SOCNAV_SUPABASE_SECRET_KEY = "<server-side Supabase secret key>"
```

The app requires a participant ID before it starts. It confirms the database write before it shows the completion screen. Responses are stored in the private Supabase table `public.questionnaire_responses`, not in GitHub or Streamlit's temporary filesystem. The schema is in `supabase/migrations/20261214_questionnaire_responses.sql`. The table has row-level security enabled and grants no access to anonymous or authenticated users; the secret key must stay server-side. The user study must still use the approved participant-information and consent process before recruitment.
