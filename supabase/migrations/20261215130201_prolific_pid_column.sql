-- The approved notice now permits a Prolific PID for matching submissions.
-- No previous anonymous response is assigned an ID retroactively.
begin;
create or replace function study_private.store_questionnaire_progress(p_record jsonb)
returns jsonb language plpgsql security definer set search_path = ''
as $$
declare
    rid text := p_record->>'response_id';
    started timestamptz := (p_record->>'started_at_utc')::timestamptz;
    state text := p_record->>'status';
    revision bigint := (p_record->>'revision')::bigint;
    pid text := p_record->>'prolific_pid';
    target text;
    previous jsonb;
    saved jsonb;
begin
    if rid is null or rid !~ '^[a-f0-9]{32}$' or started is null
       or state is null or state not in ('in_progress', 'screened_out', 'attention_failed', 'completed')
       or revision is null or revision < 1
       or (p_record #>> '{consent,agreed}') is distinct from 'true'
       or jsonb_typeof(p_record) <> 'object' then
        raise exception 'Invalid questionnaire record';
    end if;
    if pid is not null and (pid !~ '^[A-Za-z0-9]{24}$'
       or (p_record #>> '{consent,prolific_id_recording_disclosed}') is distinct from 'true') then
        raise exception 'Invalid or undisclosed Prolific PID';
    end if;
    target := 'response_' || to_char(started at time zone 'UTC', 'YYYYMMDD_HH24MISS') || '_' || rid;
    perform pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended(rid, 0));
    if pg_catalog.to_regclass(format('public.%I', target)) is null then
        execute format('create table public.%I (
            singleton boolean primary key default true check (singleton),
            response_id text not null unique, prolific_pid text,
            started_at_utc timestamptz not null, updated_at_utc timestamptz not null,
            submitted_at_utc timestamptz, status text not null,
            revision bigint not null, payload jsonb not null)', target);
        execute format('alter table public.%I enable row level security', target);
        execute format('revoke all on table public.%I from public, anon, authenticated, service_role', target);
        execute format('grant select on table public.%I to service_role', target);
    elsif not exists (select 1 from pg_catalog.pg_attribute
        where attrelid = pg_catalog.to_regclass(format('public.%I', target))
        and attname = 'prolific_pid' and not attisdropped) then
        execute format('alter table public.%I add column prolific_pid text', target);
    end if;
    execute format('select payload from public.%I where singleton', target) into previous;
    if previous is not null then
        if previous = p_record then
            return jsonb_build_object('response_id', rid, 'table_name', target, 'status', state, 'payload', previous);
        end if;
        if previous->>'status' <> 'in_progress' then raise exception 'This questionnaire is closed'; end if;
        if (previous->>'prolific_pid') is distinct from pid then
            raise exception 'The consented Prolific PID cannot change';
        end if;
        if (previous->>'revision')::bigint >= revision then
            raise exception 'A newer questionnaire revision already exists';
        end if;
    end if;
    execute format('insert into public.%I
        (singleton, response_id, prolific_pid, started_at_utc, updated_at_utc, submitted_at_utc, status, revision, payload)
        values (true, $1, $2, $3, now(), $4, $5, $6, $7)
        on conflict (singleton) do update set updated_at_utc = now(),
        submitted_at_utc = excluded.submitted_at_utc, status = excluded.status,
        revision = excluded.revision, payload = excluded.payload returning payload', target)
        into saved using rid, pid, started, (p_record->>'submitted_at_utc')::timestamptz, state, revision, p_record;
    return jsonb_build_object('response_id', rid, 'table_name', target, 'status', state, 'payload', saved);
end;
$$;
revoke all on function study_private.store_questionnaire_progress(jsonb) from public, anon, authenticated;
grant execute on function study_private.store_questionnaire_progress(jsonb) to service_role;
notify pgrst, 'reload schema';
commit;
