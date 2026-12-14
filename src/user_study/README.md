# Know2SocNav questionnaire prototype

The local questionnaire uses the complete Paper + Episode GraphRAG index used
by the staged DRIFT pipeline. The reasoning-review prototype can show exact
retrieved records. The two instruction pages keep the participant answer
separate from the review of generated actions. The system uses retrieval-augmented
generation to create short action candidates while preserving the raw evidence.

Start the three local processes from the repository root.

```bash
PYTHONPATH=src .venv/bin/python -m kg_core.graphrag.local_embedding_server
```

```bash
PYTHONPATH=src .venv-graphrag/bin/python -m user_study.retrieval_service
```

```bash
PYTHONPATH=src \
KNOW2SOCNAV_RETRIEVAL_MODE=live \
KNOW2SOCNAV_RETRIEVAL_URL=http://127.0.0.1:8770/retrieve \
KNOW2SOCNAV_INSTRUCTION_URL=http://127.0.0.1:8770/generate-instructions \
.venv/bin/streamlit run src/user_study/app.py \
  --server.address 127.0.0.1 \
  --server.port 8501 \
  --server.headless true
```

Check the retrieval service at `http://127.0.0.1:8770/health`. Open the
questionnaire at `http://127.0.0.1:8501/`.

The retrieval request contains the reviewed person state, possible next state,
accepted broad setting, reviewed social groups, other scene notes, and robot task. The service
embeds this query with the same MiniLM model used to build the index. It searches
the combined GraphRAG entity and text-unit vectors. It then expands the matched
records through the indexed source, LINK, MERGE, membership, and hierarchy
relations. The service returns exact Paper and Episode graph records.

Saving the person review starts reasoning-chain generation before the merged
reasoning page opens. The service searches the combined graph separately for
the complete scene, every reviewed person ID, and every reviewed group ID. It
then joins the relevant results into one structured reasoning chain. The
participant first selects the exact reviewed statements that matter and records
an independent explanation. The generated chain remains hidden in participant
mode until that independent answer is saved. The saved data keeps the scope of
each reasoning step, its scene facts, graph evidence, key conditions, social
expectations, and navigation principles. Counterfactual trials provide the
changed-condition cases instead of asking the model to invent exceptions.

The group tab uses separate VLM group proposals. Each proposal contains a
Group ID, its Person IDs, and one short description of what the people do
together. The participant can confirm the proposal, change it, reject it, or
add a missing group. Only confirmed or corrected groups become group scopes for
retrieval and reasoning. The saved response keeps both the VLM proposal and the
participant review.

Generate group proposals for one sample scene with Gemini from the repository
root.

```bash
PYTHONPATH=src .venv-graphrag/bin/python \
  -m stimuli.image_generation.vlm_group_proposals --scene B0
```

The instruction request also contains the participant's earlier reasoning and
the current reasoning review. The service retrieves fresh graph evidence and
starts generating six high-level candidate instructions when the participant
opens the independent-instruction page. The participant uses this generation
time to write an independent answer. The next page shows the generated actions.
Each candidate is typed as
movement, communication, or coordination. The participant sees the type and
instruction text, then assigns one of four categories. The saved response keeps
the hidden system category, reason, evidence IDs, raw evidence, and retrieval
metadata. The participant's independent instruction is not sent to the
generator.

Set `KNOW2SOCNAV_REASONING_LLM_PROFILE` and
`KNOW2SOCNAV_INSTRUCTION_LLM_PROFILE` to override the model profiles used for
live generation. Both steps default to the self-hosted `gpt_oss_20b` profile.
Gemini profiles remain available for controlled comparisons and read
`GEMINI_API_KEY` from the environment or the repository `.env` file.

Set `KNOW2SOCNAV_RETRIEVAL_MODE=demo` only when fixed interface-development
candidates are required. Live mode never falls back to those candidates.

For a two-container deployment, place the embedding model inside the retrieval
container and set `KNOW2SOCNAV_EMBEDDING_URL` to an empty value. The retrieval
service then loads `KNOW2SOCNAV_LOCAL_EMBEDDING_MODEL` directly. The Streamlit
container only needs the retrieval service URL.
