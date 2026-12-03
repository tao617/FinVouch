"""Bounded single-agent verification over immutable original-source snapshots.

This module owns no credentials, live client, launch authority, or gold data.
The execution wrapper supplies reviewed services and a task-local report lease.
"""
from copy import deepcopy
import json
from itertools import chain

from finverify_rs.core.data import canonical, digest
from finverify_rs.core.services import StageStopped
from finverify_rs._engine.acquisition import physical_availability, validate_requests
from finverify_rs._engine.interface import catalog, compact_display, expand_display, model_evidence, selector_display, execute_plan, compile_plan, operation_cost, dependency_closure, formal_records, validate_submission, parse_object, SUBMIT_SCHEMA, operator_contracts
import finverify_rs._engine.semantics as semantic_v13
from finverify_rs._engine.semantics import build_claim_messages, validate_claims, build_step_messages, validate_step, build_submit_messages, normalize_submission

MAX_STEPS = 3
STEP_CAPS = (4096, 2048, 2048)
INITIAL_CONTEXTS = 10
MAX_CONTEXTS = 20
MAX_EVIDENCE_TOKENS = 16384
MAX_INPUT_TOKENS = 65536


def candidate_prompts():
    return {'system':semantic_v13.SYSTEM,'reader':semantic_v13.CLAIM_PROMPT,
            'S0':semantic_v13.S0_PROMPT,'S1':semantic_v13.S1_PROMPT,
            'step_schema':semantic_v13.STEP_SCHEMA,'submit_schema':SUBMIT_SCHEMA,
            'selector_schema':semantic_v13.SELECTOR_SCHEMA,
            'gap_link_schema':semantic_v13.GAP_LINK_SCHEMA,
            'selector_inventory_roles':semantic_v13.SELECTOR_INVENTORY_ROLES,
            'version':15}


def emit(sink, event, payload):
    if sink is not None:
        sink(event, json.loads(canonical(payload)))


def checked_pack(pack):
    detached = json.loads(canonical(pack))
    identity = detached.pop('freeze_sha256')
    if digest(canonical(detached)) != identity:
        raise ValueError('agent_snapshot_identity_mismatch')
    detached['freeze_sha256'] = identity
    if digest(detached['display']) != detached['display_sha256']:
        raise ValueError('agent_display_identity_mismatch')
    if json.loads(detached['display'])['sources'] != detached['sources']:
        raise ValueError('agent_display_source_mismatch')
    if expand_display(detached['model_display']) != detached['sources']:
        raise ValueError('agent_compact_source_mismatch')
    return detached


def snapshot(report, tokens, statement, prior=None, bundles=(), selected_contexts=()):
    """Admit whole required bundles; previously displayed sources never change.

    Same-table additional views retain their own IDs rather than replacing a
    displayed source. The core's original-coordinate alias checks still apply.
    Optional neighbors are separately admitted and explicitly identified.
    """
    previous = checked_pack(prior) if prior is not None else None
    sources = deepcopy(previous['sources']) if previous else []
    omissions = []
    admitted = []
    role_reuses = []

    def fits(items):
        if len({item['context_id'] for item in items}) > MAX_CONTEXTS:
            return False, 'context_cap'
        compact = canonical(compact_display(items, report.name, report.sha256, []))
        if tokens.count(compact) > MAX_EVIDENCE_TOKENS:
            return False, 'evidence_token_cap'
        # Static full-envelope sizing plus dynamic history/analysis reservation.
        # The service guard additionally checks every actual complete request.
        view = {'statement': statement, 'display_sha256': '0'*64, 'sources': items}
        selectors = selector_display(catalog(view))
        static = canonical({'statement': statement, 'evidence': compact,
            'selectors': selectors, 'operators': operator_contracts(),
            'submit_schema': SUBMIT_SCHEMA})
        if tokens.count(static) + 8192 > MAX_INPUT_TOKENS:
            return False, 'complete_request_dynamic_reservation'
        return True, None

    def admit(atom, bundle, required):
        existing = {item['source_id']: item for item in sources}
        extra = []
        for item in atom:
            item = json.loads(canonical(item))
            if not report.verify_source(item):
                raise ValueError('agent_original_source_identity_mismatch')
            if item['source_id'] in existing:
                if existing[item['source_id']] != item:
                    earlier = {k:v for k,v in existing[item['source_id']].items() if k!='role'}
                    incoming = {k:v for k,v in item.items() if k!='role'}
                    if earlier != incoming:
                        raise ValueError('agent_source_identity_collision')
                    role_reuses.append({'source_id':item['source_id'],
                        'preserved_role':existing[item['source_id']].get('role'),
                        'incoming_role':item.get('role')})
            elif item['source_id'] not in {entry['source_id'] for entry in extra}:
                extra.append(item)
        ok, reason = fits(sources + extra)
        if ok:
            sources.extend(extra)
            return True
        omissions.append({'context_id': bundle.get('cid'),
            'source_ids': [item['source_id'] for item in atom],
            'required': required, 'reason': reason,
            'request_id': bundle.get('request_id'), 'delivery': 'rejected_whole_bundle'})
        return False

    def process(bundle):
        required_ids = set(bundle.get('required_source_ids', [bundle['sources'][0]['source_id']]))
        required = [item for item in bundle['sources'] if item['source_id'] in required_ids]
        if not required or not admit(required, bundle, True):
            for fallback in bundle.get('fallback_bundles', ()):
                process({**fallback,'request_id':bundle.get('request_id')})
            return
        admitted.append({'context_id': bundle.get('cid'),
                         'required_source_ids': sorted(required_ids),
                         'request_id': bundle.get('request_id')})
        for item in bundle['sources']:
            if item['source_id'] not in required_ids:
                admit([item], bundle, False)
    for bundle in bundles:
        process(bundle)
    shown = canonical({'report': report.name, 'report_sha256': report.sha256, 'sources': sources})
    compact = canonical(compact_display(sources, report.name, report.sha256, []))
    if expand_display(compact) != sources:
        raise ValueError('agent_lossless_codec_failure')
    seed_contexts = list(previous['seed_context_ids']) if previous else list(selected_contexts)
    pack = {'display': shown, 'display_sha256': digest(shown), 'sources': sources,
        'model_display': compact, 'model_display_sha256': digest(compact),
        'reference_tokens': tokens.count(compact),
        'original_display_reference_tokens': tokens.count(shown),
        'order': [item['source_id'] for item in sources],
        'seed_context_ids': seed_contexts,
        'seed_delivered_context_ids': sorted(set(seed_contexts) & {x['context_id'] for x in sources}),
        'parent_snapshot_sha256': previous['freeze_sha256'] if previous else None,
        'truncation': omissions, 'admitted_bundles': admitted,
        'role_reuses':role_reuses,
        'request_delivery': [], 'request_delivery_details': [],
        'representation': 'lossless_table_arrays_v13_append_only',
        'semantic_support': None}
    pack['freeze_sha256'] = digest(canonical(pack))
    return pack


def split_claims(task, service, prompts=None, artifact_sink=None):
    service.set_context(step='claims', snapshot_sha256=None)
    messages = build_claim_messages(task.statement)
    raw = service.llm('reader', messages, 1024)
    emit(artifact_sink, 'llm_raw', {'phase': 'reader', 'raw': raw,
        'messages_sha256': digest(canonical(messages)), 'step': 'claims', 'snapshot_sha256': None})
    claims, diagnostics = validate_claims(raw, task.statement)
    emit(artifact_sink, 'claims', {'claims': claims, 'diagnostics': diagnostics,
        'statement_sha256': digest(task.statement), 'semantic_completeness_verified': False})
    return {'claims': claims, 'diagnostics': diagnostics,
            'statement_sha256': digest(task.statement)}


def seed(task, retriever, service, prompts=None, claims=None, artifact_sink=None):
    r = service.r_condition
    service.set_context(S=None, round=0, step='seed', snapshot_sha256=None)
    candidates, retrieval = retriever.retrieve(task.statement, service.embedding(task.statement), r)
    ranked, ranking = retriever.rerank(candidates, task.statement, task.statement, service)
    selected = []
    for item in ranked:
        if item.cid not in {entry.cid for entry in selected}:
            selected.append(item)
        if len(selected) == INITIAL_CONTEXTS:
            break
    bundles = retriever.bundles(selected, r)
    pack = snapshot(retriever.report, retriever.tokens, task.statement,
                    bundles=bundles, selected_contexts=[item.cid for item in selected])
    trace = {'retrieval': retrieval, 'rerank': ranking,
        'selected_context_ids': [item.cid for item in selected],
        'selected_count': len(selected),
        'delivered_selected_count': len(pack['seed_delivered_context_ids']),
        'count_unit': 'original_context_id', 'top10_is_final_evidence_cap': False}
    emit(artifact_sink, 'seed_retrieval', trace)
    emit(artifact_sink, 'evidence_snapshot', {'pack': pack, 'step': 'seed'})
    return pack, trace


def namespace_plan(plan, step):
    """Rename operation IDs only, retaining exact selectors and all parameters."""
    if plan is None or not isinstance(plan, dict):
        return deepcopy(plan), {}
    result = deepcopy(plan)
    names = {}
    for group in ('leaves', 'nodes'):
        entries = result.get(group, [])
        if isinstance(entries, list):
            for item in entries:
                if isinstance(item, dict) and isinstance(item.get('id'), str):
                    names[item['id']] = 'step'+str(step)+'_'+item['id']
    for group in ('leaves', 'nodes'):
        entries = result.get(group, [])
        if isinstance(entries, list):
            for item in entries:
                if not isinstance(item, dict): continue
                if isinstance(item.get('id'), str): item['id'] = names.get(item['id'], item['id'])
                if isinstance(item.get('inputs'), list):
                    item['inputs'] = [names.get(value, value) if isinstance(value,str) else value for value in item['inputs']]
                if isinstance(item.get('exponent_ref'), str):
                    item['exponent_ref'] = names.get(item['exponent_ref'], item['exponent_ref'])
                parameters = item.get('parameters')
                if isinstance(parameters,dict) and isinstance(parameters.get('exponent_ref'),str):
                    parameters['exponent_ref'] = names.get(parameters['exponent_ref'],parameters['exponent_ref'])
    if isinstance(result.get('outputs'), list):
        result['outputs'] = [names.get(value, value) if isinstance(value,str) else value for value in result['outputs']]
    return result, names


def execute_bounded(plan, view, fragments, used_outputs, used_units, used_items=0):
    """Keep the original 16-output/800-operation allowance across all steps."""
    declared = plan.get('outputs',[]) if isinstance(plan,dict) else []
    items = sum(len(plan.get(key,[])) for key in ('leaves','nodes')
                if isinstance(plan.get(key),list)) if isinstance(plan,dict) else 0
    if used_items + items > 2000:
        raise ValueError('agent_cumulative_calculation_submitted_item_cap')
    if isinstance(declared,list) and used_outputs + len(declared) > 16:
        raise ValueError('agent_cumulative_calculation_output_cap')
    compiled, _ = compile_plan(plan,view,fragments)
    potential = 0
    if compiled is not None:
        by_id = {item['id']:item for item in compiled['leaves']+compiled['nodes']}
        node_ids = {item['id'] for item in compiled['nodes']}
        for output in compiled['outputs']:
            closure = dependency_closure(output,by_id,node_ids)
            cost = sum(operation_cost(item) for item in compiled['nodes'] if item['id'] in closure)
            # The existing executor rejects a >50-unit output without running it.
            if cost <= 50:
                potential += cost
    if used_units + potential > 800:
        raise ValueError('agent_cumulative_calculation_operation_cap')
    return execute_plan(plan,view,fragments)


def supplemental(task, current, requests, retriever, service, claims, sink, step, request_indices=None):
    """Validate all optional actions before dispatch; score their actual gap query."""
    if (len(requests) > 3 or sum(x.get('kind') == 'query' for x in requests if isinstance(x,dict)) > 1
            or sum(x.get('kind') == 'read' for x in requests if isinstance(x,dict)) > 2):
        raise ValueError('agent_request_batch_cap')
    request_indices = request_indices or list(range(len(requests)))
    if len(request_indices) != len(requests):
        raise ValueError('agent_optional_request_index_mapping')
    valid, records = validate_requests({'requests': requests}, current, retriever.report, task.statement)
    claim_map = {item['id']:item['text'] for item in claims}
    bundle_iterators = []
    traces = []
    table_targets = []
    for entry in valid:
        request, prepared = entry['request'], entry['prepared']
        if request.get('claim_id') not in claim_map:
            records[entry['request_index']].update(status='rejected', reason='agent_request_claim_id')
            continue
        if not isinstance(request.get('gap'),str) or not request['gap'].strip():
            records[entry['request_index']].update(status='rejected', reason='agent_request_gap_required')
            continue
        rid = 'step'+str(step)+'_request-'+str(request_indices[entry['request_index']])
        service.set_context(round=step+1, request_id=rid)
        if prepared['kind'] == 'query':
            # The neutral query is produced with subclaim, missing field and
            # invariant constraints by both S protocols. No target-label filter.
            target = claim_map[request['claim_id']]
            query_fields = {'target_claim':target,'gap':request['gap'],
                'constraints':request.get('constraints',{}),'query':prepared['query']}
            if target != task.statement:
                query_fields['original_statement'] = task.statement
            query = canonical(query_fields)
            candidates, rt = retriever.retrieve(query, service.embedding(query), service.r_condition)
            ranked, rr = retriever.rerank(candidates[:30], query, query, service)
            visible_ids = {source['source_id'] for source in current['sources']}
            new, skipped, selected = [], [], []
            for bundle in retriever.bundles(ranked[:30], service.r_condition):
                required = bundle.get('required_source_ids', [bundle['sources'][0]['source_id']])
                novel_required = [source_id for source_id in required if source_id not in visible_ids]
                if not novel_required:
                    skipped.append({'context_id':bundle['cid'],'required_source_ids':list(required)})
                    continue
                new.append(bundle)
                selected.append({'context_id':bundle['cid'],'novel_required_source_ids':novel_required})
                if len(new) == 3:
                    break
            traces.append({'request_id': rid,'effective_query':query,'retrieval': rt, 'rerank': rr,
                'selection':{'maximum_bundles':3,'skipped_already_displayed_packages':skipped,
                             'selected_novel_packages':selected}})
        elif prepared['kind'] == 'table':
            full = prepared['full']
            new = [{**full,'fallback_bundles':prepared['chunks']}]
            table_targets.append({'request_id':rid,'kind':'read',
                'context_id':prepared['coordinate']['context_id'],
                'table_index':prepared['coordinate']['table_index'],
                'requested_rows':list(prepared['requested'])})
        else:
            # Neighbors are original-source reads, not scored retrieval hits.
            new = []
            for cid in prepared['context_ids']:
                units = retriever.base.units(cid, 1024, 128) if hasattr(retriever,'base') else retriever.units(cid,1024,128)
                for unit in units[:2]:
                    new.append({'cid':cid,'sources':[unit], 'required_source_ids':[unit['source_id']]})
        def tagged(entries=new, request_id=rid):
            for bundle in entries:
                tagged_bundle = deepcopy({k:v for k,v in bundle.items() if k!='fallback_bundles'})
                if 'fallback_bundles' in bundle:
                    tagged_bundle['fallback_bundles'] = bundle['fallback_bundles']
                tagged_bundle['request_id'] = request_id
                yield tagged_bundle
        bundle_iterators.append(tagged())
    updated = snapshot(retriever.report, retriever.tokens, task.statement, current,
                       chain.from_iterable(bundle_iterators))
    for record in records:
        original_index = request_indices[record['request_index']]
        record['normalized_request_index'] = record['request_index']
        record['request_index'] = original_index
        record['request_id'] = 'request-'+str(original_index)
    before = {item['source_id'] for item in current['sources']}
    novel = [item['source_id'] for item in updated['sources'] if item['source_id'] not in before]
    deliveries = []
    for target in table_targets:
        delivered = set()
        for source in updated['sources']:
            loc = source.get('locator',{})
            if source['context_id']==target['context_id'] and loc.get('table_index')==target['table_index']:
                delivered.update(loc['rows'])
        wanted = set(target['requested_rows']); actual = wanted & delivered
        deliveries.append({**target,'delivered_requested_rows':sorted(actual),
            'unshown_requested_rows':sorted(wanted-actual),
            'status':'complete' if actual==wanted else 'partial' if actual else 'rejected',
            'unshown_rows_are_unknown':True,'semantic_completeness_verified':False})
    detail = {'step': step, 'request_validation': records, 'traces': traces,
        'new_source_ids': novel, 'original_snapshot_sha256': current['freeze_sha256'],
        'updated_snapshot_sha256': updated['freeze_sha256'],
        'deliveries':deliveries,
        'progress': bool(novel), 'semantic_gap_resolution_verified': False,
        'truncation': updated['truncation']}
    emit(sink, 'supplement', detail)
    return updated, detail


def solve_agent(task, seed, s, retriever, service, prompts=None, claims=None, artifact_sink=None):
    current = checked_pack(seed)
    seed_hash = current['freeze_sha256']
    claims = claims or {'claims': [{'id':'c_root','text':task.statement,'start':0,'end':len(task.statement)}], 'diagnostics':[]}
    claim_list = claims['claims'] if isinstance(claims,dict) else claims
    claim_ids = [item['id'] for item in claim_list]
    history, tool_executions, all_outputs, all_nodes, compiled_plans = [], [], [], [], []
    protocol_diagnostics, evidence_history = [], []
    stop_reason = 'step_cap'
    for step in range(MAX_STEPS):
        emit(artifact_sink, 'evidence_snapshot', {'pack': current, 'step': step})
        view = {'statement': task.statement, 'display_sha256': current['display_sha256'], 'sources': current['sources']}
        fragments = catalog(view)
        tools = [{'output_id':item['id'], 'status':item['status'],
                  'result':item.get('value'), 'error':item.get('error')}
                 for item in all_outputs]
        limits = {'step':step,'remaining_supplement_rounds':MAX_STEPS-step-1,
            'max_requests':3 if step < MAX_STEPS-1 else 0, 'max_queries':1,
            'remaining_evidence_tokens':max(0,MAX_EVIDENCE_TOKENS-current['reference_tokens']),
            'remaining_context_slots':MAX_CONTEXTS-len({source['context_id'] for source in current['sources']}),
            'available_physical_coordinates':physical_availability(retriever.report,current['sources'])}
        messages = build_step_messages(task.statement, claim_list, current, s, history[-2:], tools, limits)
        service.set_context(S=s, round=step, step=step, request_id=None, snapshot_sha256=current['freeze_sha256'])
        raw = service.llm('analysis', messages, STEP_CAPS[step], {'pack':current})
        emit(artifact_sink, 'llm_raw', {'phase':'analysis','raw':raw,
            'messages_sha256':digest(canonical(messages)), 'step':step,
            'snapshot_sha256':current['freeze_sha256']})
        analysis, diagnostics = validate_step(raw, s, claim_ids, view, fragments)
        protocol_diagnostics.extend(diagnostics)
        emit(artifact_sink, 'agent_step', {'step':step, 'analysis':analysis,
            'diagnostics':diagnostics, 'snapshot_sha256':current['freeze_sha256']})
        plan, mapping = namespace_plan(analysis.get('calculation_plan'), step)
        compiled, computation, errors = execute_bounded(plan, view, fragments,
            len(all_outputs),sum(item['execution'].get('operation_units',0) for item in tool_executions),
            sum(item['submitted_items'] for item in tool_executions))
        all_outputs.extend(deepcopy(computation.get('outputs',[])))
        all_nodes.extend(deepcopy(computation.get('nodes',[])))
        submitted_items = sum(len(plan.get(key,[])) for key in ('leaves','nodes')
            if isinstance(plan.get(key),list)) if isinstance(plan,dict) else 0
        tool_executions.append({'step':step,'execution':computation,'contract_errors':errors,
                                'submitted_items':submitted_items})
        compiled_plans.append({'step':step,'plan':compiled,'id_mapping':mapping})
        emit(artifact_sink, 'computation', {'step':step,'original_plan':analysis.get('calculation_plan'),
            'id_mapping':mapping,'compiled_calculation_plan':compiled,
            'calculation_execution':computation,'plan_contract_errors':errors,
            'snapshot_sha256':current['freeze_sha256']})
        evidence_history.append({'step':step,'snapshot_sha256':current['freeze_sha256'],
            'display_sha256':current['display_sha256'], 'source_count':len(current['sources'])})
        history.append(analysis)
        if analysis['action'] == 'submit':
            stop_reason = 'agent_submit'; break
        if step == MAX_STEPS-1:
            if analysis.get('requests'):
                history[-1] = {**analysis,'request_delivery':{
                    'status':'not_executed_step_cap','requests_not_executed':len(analysis['requests'])}}
            stop_reason = 'step_cap'; break
        requests = analysis.get('requests',[])
        if not requests:
            # A tool result gets one feedback step. A continue without a new
            # source request or any calculation is a genuine no-progress stop.
            if plan is not None:
                continue
            stop_reason = 'no_action_progress'; break
        decisions = analysis.get('_program',{}).get('request_decisions',[])
        admitted_indices = {item['normalized_index']:item['original_index'] for item in decisions
                            if item.get('status')=='admitted'}
        request_indices = [admitted_indices.get(index,index) for index in range(len(requests))]
        updated, progress = supplemental(task,current,requests,retriever,service,
                                         claim_list,artifact_sink,step,request_indices)
        # Candidate pools and rank plans contain original text not admitted to
        # the model snapshot. Keep all of it exclusively in saved artifacts.
        delivery_summary = {'step':step,'new_source_ids':progress['new_source_ids'],
            'progress':progress['progress'],
            'requests':[{'request_id':record['request_id'],'status':record['status'],
                         'reason':record.get('reason')} for record in progress['request_validation']],
            'rejected_bundles':len(progress['truncation'])}
        delivery_summary['table_reads'] = [{'request_id':item['request_id'],'status':item['status'],
            'requested_rows':len(item['requested_rows']),
            'delivered_rows':len(item['delivered_requested_rows']),
            'unshown_rows_are_unknown':True} for item in progress['deliveries']]
        history[-1] = {**analysis,'request_delivery':delivery_summary}
        current = updated
        if not progress['progress']:
            stop_reason = 'no_new_evidence'
            break
    aggregate = {'outputs':all_outputs,'nodes':all_nodes,'steps':tool_executions,
                 'semantic_support':None}
    view = {'statement':task.statement,'display_sha256':current['display_sha256'],'sources':current['sources']}
    fragments = catalog(view)
    # If a no-progress request changed only bookkeeping, final snapshot still
    # must be persisted and bound before final model dispatch.
    emit(artifact_sink, 'evidence_snapshot', {'pack':current,'step':'final'})
    messages = build_submit_messages(task.statement,current,
        {'claims':claim_list,'history':history,'stop_reason':stop_reason},aggregate)
    service.set_context(S=s,round=None,step='final',request_id=None,snapshot_sha256=current['freeze_sha256'])
    raw = service.llm('submit',messages,2048,{'pack':current,'computation':aggregate})
    emit(artifact_sink, 'llm_raw', {'phase':'submit','raw':raw,
        'messages_sha256':digest(canonical(messages)), 'step':'final',
        'snapshot_sha256':current['freeze_sha256']})
    answer = parse_object(raw)
    normalized_answer, normalization_diagnostics = normalize_submission(answer,view,fragments)
    validation = validate_submission(normalized_answer,view,fragments,aggregate)
    validation['diagnostics'].extend(protocol_diagnostics)
    validation['diagnostics'].extend(normalization_diagnostics)
    if any(item.get('layer')=='s1_protocol' and item.get('severity')!='info' for item in protocol_diagnostics):
        validation['product_valid'] = False
    emit(artifact_sink,'validation',validation)
    if not validation['valid']:
        raise ValueError('agent_final_submission_contract')
    records = formal_records(aggregate)
    result = {'answer':{'label':answer['label'],'explanation':validation['explanation'],
              'citations':validation['citations'],'calculations':records},
        'analysis':history[-1], 'agent_history':history, 'model_submission':answer,
        'normalized_model_submission':normalized_answer,
        'interface_normalization_diagnostics':normalization_diagnostics,
        'claims_diagnostics':claims.get('diagnostics',[]) if isinstance(claims,dict) else [],
        'calculation_execution':aggregate, 'compiled_calculation_plans':compiled_plans,
        'compiled_calculation_plan':compiled_plans[-1]['plan'],
        'calculation_checks':[{'calculation':item,'matches_executed':True} for item in records],
        'plan_contract_errors':[item for execution in tool_executions for item in execution['contract_errors']],
        'citation_checks':validation['citation_checks'],
        'shared_seed_sha256':seed_hash,'display_sha256':current['display_sha256'],
        'freeze_sha256':current['freeze_sha256'],'evidence_input_sha256':digest(model_evidence(task.statement,current)),
        'final_pack':current,'evidence_history':evidence_history,'stop_reason':stop_reason,
        'agent_steps':len(history),'prediction_delivered':validation['prediction_delivered'],
        'product_valid':validation['product_valid'], 'legacy_strict_valid':validation['legacy_strict_valid'],
        'validation_diagnostics':validation['diagnostics'],'provenance_status':validation['provenance_status'],
        'used_output_ids':validation['rendered_output_ids'],
        'numeric_provenance':validation['numeric_provenance'],
        'semantic_support':None,'explanation_fidelity':None,'interface_version':15}
    emit(artifact_sink,'assembled',result)
    return result
