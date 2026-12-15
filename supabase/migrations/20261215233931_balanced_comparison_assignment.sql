-- Allocation metadata only. Research answers remain in independent response tables.
begin;
create table if not exists study_private.comparison_assignments (
    response_id text not null check (response_id ~ '^[a-f0-9]{32}$'),
    group_id text not null,
    main_id text not null,
    allocation jsonb not null,
    assigned_at_utc timestamptz not null default now(),
    primary key (group_id, response_id, main_id)
);
alter table study_private.comparison_assignments enable row level security;
revoke all on study_private.comparison_assignments from public, anon, authenticated;
grant select, insert, update on study_private.comparison_assignments to service_role;
create policy server_only_comparison_allocations on study_private.comparison_assignments
    for all to service_role using (true) with check (true);

create or replace function study_private.assign_questionnaire_comparisons(p_record jsonb)
returns jsonb language plpgsql security invoker set search_path = ''
as $$
declare
    rid text := p_record->>'response_id';
    grp text := p_record->>'group_id';
    main text := p_record->>'main_id';
    pool jsonb := p_record->'candidates';
    previous jsonb;
    picked jsonb := '[]';
    candidate jsonb;
    result jsonb;
    target_count integer;
begin
    if rid is null or rid !~ '^[a-f0-9]{32}$'
       or grp is null or length(grp) not between 1 and 160
       or main is null or main !~ '^[A-Za-z0-9_#-]{1,80}$'
       or pool is null or jsonb_typeof(pool) <> 'array'
       or jsonb_array_length(pool) > 200 then
        raise exception 'Invalid comparison assignment request';
    end if;
    if exists (select 1 from jsonb_array_elements(pool) c
               where c->>'id' is null or c->>'id' !~ '^[A-Za-z0-9_#-]{1,80}$'
                  or c->>'condition' is null or c->>'condition' !~ '^[A-Za-z0-9_#-]{1,80}$'
                  or c->>'id' = main)
       or (select count(*) <> count(distinct c->>'id') from jsonb_array_elements(pool) c) then
        raise exception 'Invalid available comparison candidates';
    end if;
    -- One group lock makes concurrent arrivals observe the last committed assignment.
    perform pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended('comparison:' || grp, 0));
    select a.allocation into previous from study_private.comparison_assignments a
        where a.group_id = grp and a.response_id = rid and a.main_id = main;
    -- Preserve available targets on refresh. Replace only targets that were retired.
    select coalesce(jsonb_agg(old.item order by old.pos), '[]'::jsonb) into picked
        from jsonb_array_elements(coalesce(previous->'selected', '[]'::jsonb)) with ordinality old(item,pos)
        where exists (select 1 from jsonb_array_elements(pool) c where c = old.item);
    select least(3, count(distinct c->>'condition')) into target_count from jsonb_array_elements(pool) c;
    while jsonb_array_length(picked) < target_count loop
        select c into candidate from jsonb_array_elements(pool) c
        where not exists (select 1 from jsonb_array_elements(picked) p where p->>'condition' = c->>'condition')
        order by
          (select count(*) from study_private.comparison_assignments a,
                lateral jsonb_array_elements(a.allocation->'selected') old
             where a.group_id = grp and not (a.response_id = rid and a.main_id = main)
               and old->>'condition' = c->>'condition'),
          (select count(*) from study_private.comparison_assignments a,
                lateral jsonb_array_elements(a.allocation->'selected') old
             where a.group_id = grp and not (a.response_id = rid and a.main_id = main)
               and old->>'id' = c->>'id'),
          pg_catalog.md5(rid || ':' || jsonb_array_length(picked)::text || ':' || (c->>'id'))
        limit 1;
        exit when candidate is null;
        picked := picked || jsonb_build_array(candidate);
    end loop;
    result := jsonb_build_object(
        'response_id', rid, 'group_id', grp, 'main_id', main,
        'selected', picked,
        'selected_ids', (select coalesce(jsonb_agg(p->>'id'), '[]'::jsonb) from jsonb_array_elements(picked) p),
        'candidates', pool,
        'method', 'least_assigned_available_v1',
        'assigned_at_utc', coalesce(previous->>'assigned_at_utc', now()::text)
    );
    insert into study_private.comparison_assignments as a (response_id, group_id, main_id, allocation)
        values (rid, grp, main, result)
        on conflict (group_id, response_id, main_id) do update set allocation = excluded.allocation;
    return result;
end;
$$;
revoke all on function study_private.assign_questionnaire_comparisons(jsonb) from public, anon, authenticated;
grant execute on function study_private.assign_questionnaire_comparisons(jsonb) to service_role;

create or replace function public.assign_questionnaire_comparisons(p_record jsonb)
returns jsonb language sql security invoker set search_path = ''
as $$ select study_private.assign_questionnaire_comparisons(p_record); $$;
revoke all on function public.assign_questionnaire_comparisons(jsonb) from public, anon, authenticated;
grant execute on function public.assign_questionnaire_comparisons(jsonb) to service_role;
notify pgrst, 'reload schema';
commit;
