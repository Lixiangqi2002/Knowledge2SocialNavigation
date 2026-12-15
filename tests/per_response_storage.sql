-- Live smoke test: all example tables and rows roll back. No research answers are read.
begin;
set local role service_role;
do $$
declare
    first_record jsonb := '{"response_id":"11111111111111111111111111111111","prolific_pid":"abcdef0123456789abcdef01","started_at_utc":"2000-01-01T00:00:00Z","revision":1,"status":"in_progress","consent":{"agreed":true,"prolific_id_recording_disclosed":true},"image_id":"TEST_ONLY","answers":{"test":true}}';
    second_record jsonb;
    first_result jsonb;
    second_result jsonb;
    stored_status text;
    stored_pid text;
begin
    first_result := public.store_questionnaire_progress(first_record);
    execute format('select prolific_pid from public.%I', first_result->>'table_name') into stored_pid;
    assert stored_pid = first_record->>'prolific_pid', 'The consented PID must be visible in its private response table';
    second_record := first_record || '{"response_id":"22222222222222222222222222222222"}';
    second_result := public.store_questionnaire_progress(second_record);
    assert first_result->>'table_name' <> second_result->>'table_name', 'Responses must use different tables';
    assert not has_table_privilege('anon', 'public.' || (first_result->>'table_name'), 'SELECT'), 'Anonymous read must be denied';
    assert not has_table_privilege('authenticated', 'public.' || (first_result->>'table_name'), 'INSERT'), 'Client writes must be denied';
    assert not has_table_privilege('service_role', 'public.' || (first_result->>'table_name'), 'INSERT'), 'Server writes must use the restricted function';
    assert not has_function_privilege('anon', 'public.store_questionnaire_progress(jsonb)', 'EXECUTE'), 'Anonymous RPC must be denied';
    assert not has_function_privilege('authenticated', 'study_private.store_questionnaire_progress(jsonb)', 'EXECUTE'), 'Private RPC must be denied';
    begin
        perform public.store_questionnaire_progress(first_record || '{"revision":2,"prolific_pid":"abcdef0123456789abcdef02"}');
        raise exception 'Expected PID-change rejection';
    exception when raise_exception then
        if sqlerrm <> 'The consented Prolific PID cannot change' then raise; end if;
    end;
    first_record := first_record || '{"revision":2,"status":"attention_failed","answers":{"test":true,"attention_passed":false}}';
    first_result := public.store_questionnaire_progress(first_record);
    assert first_result->'payload' = first_record, 'The submitted snapshot must match';
    assert public.store_questionnaire_progress(first_record) = first_result, 'A retry must not create a second response';
    execute format('select status from public.%I', second_result->>'table_name') into stored_status;
    assert stored_status = 'in_progress', 'One response must not change another response';
    begin
        perform public.store_questionnaire_progress(first_record || '{"revision":3,"status":"in_progress"}');
        raise exception 'Expected closed-response rejection';
    exception when raise_exception then
        if sqlerrm <> 'This questionnaire is closed' then raise; end if;
    end;
end;
$$;
rollback;
select 'PASS: separate tables, saved snapshots, safe retry, terminal lock, and private permissions. Test data rolled back.' as result;
