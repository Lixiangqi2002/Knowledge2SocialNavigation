# Questionnaire response storage

Each consenting questionnaire session has one table in the `public` schema. Its name is `response_<UTC start time>_<random response ID>`. The timestamp groups sessions by start time. The random ID prevents collisions, including when two people start at the same time. The table name does not contain a Prolific ID.

After consent to the updated notice, a valid `PROLIFIC_PID` from the study link is saved in the private `prolific_pid` column and response payload. The ID is frozen at consent. It is used only to match and manage study submissions. `STUDY_ID`, `SESSION_ID`, and legacy PID hashes are not recorded. The app does not add a PID to responses collected under the previous anonymous notice. Responses without a platform ID, such as supervisor trials, remain possible.

The table contains one current response snapshot. Each explicit Save or Submit updates that snapshot. Columns include the start time, last save time, final submission time, status, revision, and JSON payload. Status is `in_progress`, `screened_out`, `attention_failed`, or `completed`. No-consent sessions do not create a response table. Designer previews do not write research responses.

`public.store_questionnaire_progress` is a server-only API wrapper. Its private implementation creates and updates only validated response tables. Anonymous and authenticated clients cannot call either function or access the tables. The existing Streamlit secret key stays on the server. Each response table has row-level security enabled.

The database accepts an identical revision again if a network reply is lost. It rejects older revisions. After a terminal outcome, it accepts only an exact retry. The app locks the final submitted snapshot until the database confirms it.

The former shared table, `public.questionnaire_responses`, is preserved. The current app does not write new answers to it. Existing records were not moved or deleted.

The migration is in `migrations/20261215124513_per_response_tables.sql`. The live smoke test is in `../tests/per_response_storage.sql`. It checks response isolation, retries, terminal locking, and permissions inside a transaction, then rolls back all example tables and rows.
