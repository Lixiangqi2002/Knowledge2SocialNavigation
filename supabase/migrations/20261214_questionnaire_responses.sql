-- Participant answers stay private. Only the server-side service role writes.
create table if not exists public.questionnaire_responses (
    response_id text primary key,
    participant_id text not null,
    image_id text not null,
    submitted_at_utc timestamptz not null,
    payload jsonb not null,
    received_at_utc timestamptz not null default now()
);

alter table public.questionnaire_responses enable row level security;
revoke all on public.questionnaire_responses from anon, authenticated;
grant usage on schema public to service_role;
grant select, insert, update on public.questionnaire_responses to service_role;

create index if not exists questionnaire_responses_participant_idx
    on public.questionnaire_responses (participant_id);
