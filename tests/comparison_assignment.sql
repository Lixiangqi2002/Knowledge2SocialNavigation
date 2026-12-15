-- Test only allocation metadata, inside a rolled-back transaction.
begin;
set local role service_role;
do $$
declare
    pool jsonb := '[]';
    request jsonb;
    first_result jsonb;
    again jsonb;
    revised jsonb;
    retired text;
    spread integer;
begin
    for c in 1..6 loop
        for a in 1..2 loop
            pool := pool || jsonb_build_array(jsonb_build_object('id', 'C' || c || '_A' || a, 'condition', 'C' || c));
        end loop;
    end loop;
    for n in 1..60 loop
        request := jsonb_build_object('response_id', md5('comparison-test-' || n),
            'group_id', '__test_balanced_assignments__', 'main_id', 'B0', 'candidates', pool);
        again := public.assign_questionnaire_comparisons(request);
        assert jsonb_array_length(again->'selected_ids') = 3, 'Exactly three comparisons';
        assert (select count(distinct p->>'condition') = 3 from jsonb_array_elements(again->'selected') p), 'Distinct conditions';
        if n = 1 then
            first_result := again;
            assert public.assign_questionnaire_comparisons(request) = first_result, 'Retry must preserve the assignment';
        end if;
    end loop;
    select max(n) - min(n) into spread from (
        select p->>'condition', count(*) n from study_private.comparison_assignments a,
            lateral jsonb_array_elements(a.allocation->'selected') p
        where a.group_id = '__test_balanced_assignments__' group by 1
    ) counts;
    assert spread <= 1, 'Condition frequencies must balance';
    select max(n) - min(n) into spread from (
        select p->>'id', count(*) n from study_private.comparison_assignments a,
            lateral jsonb_array_elements(a.allocation->'selected') p
        where a.group_id = '__test_balanced_assignments__' group by 1
    ) counts;
    assert spread <= 1, 'Image alternatives must balance';
    retired := first_result->'selected_ids'->>0;
    request := jsonb_build_object('response_id', md5('comparison-test-1'),
        'group_id', '__test_balanced_assignments__', 'main_id', 'B0',
        'candidates', (select jsonb_agg(c) from jsonb_array_elements(pool) c where c->>'id' <> retired));
    revised := public.assign_questionnaire_comparisons(request);
    assert not (revised->'selected_ids' ? retired), 'A deleted image cannot be assigned';
    assert (select count(*) = 2 from jsonb_array_elements(first_result->'selected_ids') p
            where p #>> '{}' <> retired and revised->'selected_ids' @> jsonb_build_array(p)), 'Surviving assignments must stay';
    assert not has_table_privilege('anon', 'study_private.comparison_assignments', 'SELECT'), 'No anonymous access';
    assert not has_function_privilege('anon', 'public.assign_questionnaire_comparisons(jsonb)', 'EXECUTE'), 'No anonymous RPC';
    assert not has_function_privilege('authenticated', 'public.assign_questionnaire_comparisons(jsonb)', 'EXECUTE'), 'No client RPC';
end;
$$;
rollback;
select 'PASS: three distinct conditions, balanced counts, stable retries, deletion replacement, and server-only permissions. Test allocations rolled back.' as result;
