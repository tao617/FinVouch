"""Bounded report reads and lossless compact delivery, no post-freeze access."""
from copy import deepcopy
from bisect import bisect_left
import json
from finverify_rs.core.data import canonical, digest
from finverify_rs.core.retrieval import Candidate
from finverify_rs.core.run import second_round
from finverify_rs._engine.preparation import freeze
from finverify_rs._engine.interface import parse_object, compact_display, expand_display, catalog, selector_display, calculation_schema, operator_contracts, SUBMIT_SCHEMA, SUBMIT_PREFIX, CHECK_STATUS_SUFFIX, model_evidence, candidate_prompts

READER_SCHEMA='''Return JSON {requests:[{kind:"query",query:string,reason:string} or {kind:"read",source_id:string,mode:"neighbors"|"full_table"|"table_headers"|"table_rows",rows?:[physical row integers],reason:string}]}. At most three requests, no label or judgment. Use only a source's advertised available_modes. For table_rows explicitly select one to thirty-two distinct physical rows from its physical row ranges; reader-visible rows and known HTML header/rowspan dependencies are preserved; arbitrary td header semantics remain unverified. The row_limit counts your selected rows. Full tables or distant rows may exceed budget: delivery then remains partial, with earlier visible material retained. All table reads address a currently visible table source; generated row metadata are coordinates, not report facts. An invalid optional request is recorded as rejected and never changes into a different read. Partial or rejected delivery never proves unseen rows absent.'''
MAX_EVIDENCE_TOKENS=16384
MAX_CONTEXTS=20
OPTIONAL_REJECTION_RESERVE=1024
MAX_REJECTION_COVERAGE_BYTES=2000


def intervals(values):
    result=[]
    for value in sorted(set(values)):
        if result and value==result[-1][1]+1: result[-1][1]=value
        else: result.append([value,value])
    return result


def table_row_closure(report,cid,ti,indices):
    """Retain known HTML structure, without guessing td header semantics.

    The complete reader-visible row set is protected separately by union. HTML
    explicit headers, header-ID links and rowspan origins are source-level
    dependencies. Arbitrary untagged td headers cannot be certified from tags;
    that uncertainty remains explicit rather than imposing a huge table prefix.
    """
    rows=report.tables[cid][ti]['rows'];available={row['row'] for row in rows}
    selected=set(indices)
    if not selected or any(type(i) is not int or i not in available for i in selected):
        raise ValueError('invalid_physical_structure_rows')
    by_id={}
    for row in rows:
        if row['explicit_header']:selected.add(row['row'])
        for cell in row['cells']:
            identity=cell.get('attributes',{}).get('id')
            if isinstance(identity,str):by_id.setdefault(identity,set()).add(row['row'])
    while True:
        closed=set(selected);ordered=sorted(selected)
        for row in rows:
            for cell in row['cells']:
                position=bisect_left(ordered,cell['row'])
                if position<len(ordered) and ordered[position]<cell['row']+cell['rowspan']:
                    closed.add(row['row']);break
            if row['row'] not in selected:continue
            for cell in row['cells']:
                references=cell.get('attributes',{}).get('headers',[])
                if isinstance(references,str):references=references.split()
                if isinstance(references,(list,tuple)):
                    for reference in references:
                        if isinstance(reference,str):closed.update(by_id.get(reference,()))
        if closed==selected:return sorted(closed)
        selected=closed


def table_request(report,source,request):
    loc=source['locator']
    if 'table_index' not in loc: raise ValueError('table_read_requires_table')
    cid,ti=source['context_id'],loc['table_index']
    rows=report.tables[cid][ti]['rows'];allrows=[row['row'] for row in rows]
    mode=request['mode']
    if mode=='full_table':selected=allrows
    elif mode=='table_headers':selected=list(loc['rows'])
    else:
        selected=request.get('rows')
        if (not isinstance(selected,list) or not 1<=len(selected)<=32
                or any(type(i) is not int or i not in allrows for i in selected)
                or len(set(selected))!=len(selected)): raise ValueError('bounded_physical_rows_required')
    # A legal supplementary read is a union with the rows actually shown to the
    # reader. It must never replace that source's original physical structure.
    requested=table_row_closure(report,cid,ti,set(selected)|set(loc['rows']))
    def bundle(indices):
        src=report.table_source(cid,ti,table_row_closure(report,cid,ti,indices))
        return {'cid':cid,'sources':[src],'required_source_ids':[src['source_id']],
            'unresolved':'reader_visible_rows_and_known_html_structure_preserved;td_header_scope_and_footnote_semantics_not_verified'}
    full=bundle(requested)
    # Try the complete union once, then smallest increments. Every increment
    # carries its known HTML closure; a budget rejection cannot drop earlier rows.
    def chunks():
        # Materialize fallbacks only if complete union admission fails. A large
        # full-table request must not eagerly build one duplicate source per row.
        yield bundle(loc['rows'])
        for index in requested:
            if index not in loc['rows']:yield bundle([index])
    return requested,full,chunks(),{'context_id':cid,'table_index':ti,
        'available_row_ranges':intervals(allrows),
        'explicit_selected_row_ranges':intervals(selected),
        'structural_closure_policy':'reader_visible_union_explicit_headers_rowspan_origins_html_headers_id_fixed_point',
        'structural_row_ranges':intervals(requested),
        'header_scope_semantics_verified':False}


def physical_availability(report,sources):
    result=[]
    for source in sources:
        entry={'source_id':source['source_id'],'available_modes':['neighbors']}
        if 'table_index' in source['locator']:
            rows=report.tables[source['context_id']][source['locator']['table_index']]['rows']
            entry.update(available_modes=['neighbors','full_table','table_headers','table_rows'],
                row_limit=32,physical_row_ranges=intervals([row['row'] for row in rows]),
                visible_physical_row_ranges=intervals(source['locator']['rows']),unshown_rows_unknown=True)
        result.append(entry)
    return result



def delivery_summary(records):
    """Bounded model status; full exact ranges remain in frozen program details.

    Source rows already carry their physical coordinates. Repeating all sparse
    request ranges can consume the reservation and evict previously shown
    evidence. Counts and status report partial delivery without that duplicate.
    """
    result=[]
    for entry in records:
        if entry.get('status')=='rejected' and 'requested_row_ranges' not in entry and 'requested_candidate_contexts' not in entry:
            result.append(deepcopy(entry));continue
        record={key:deepcopy(entry[key]) for key in
            ('request_id','request_index','kind','mode','status','status_scope','fact_completeness',
             'context_id','table_index','unshown_rows_are_unknown','scope_semantics_verified') if key in entry}
        if 'requested_row_ranges' in entry:
            def row_count(key):return sum(end-start+1 for start,end in entry[key])
            record.update(requested_row_count=row_count('requested_row_ranges'),
                delivered_requested_row_count=row_count('delivered_row_ranges'),
                unshown_requested_row_count=row_count('unshown_requested_row_ranges'),
                header_scope_semantics_verified=False)
        elif 'requested_candidate_contexts' in entry:
            record.update(requested_candidate_context_count=len(entry['requested_candidate_contexts']),
                delivered_candidate_context_count=len(entry['delivered_candidate_contexts']),
                unshown_candidate_context_count=len(entry['unshown_candidate_contexts']))
        else:
            # Already summarized input (e.g. a final invariant check).
            record=deepcopy(entry)
        record['delivery_details']='request_delivery_details'
        result.append(record)
    return result


def payload_tokens(tokens,prompts,content,maximum):
    return tokens.count(canonical({'model':'deepseek-flash','messages':[{'role':'system','content':prompts['system']},{'role':'user','content':content}],'max_tokens':maximum,'thinking':{'type':'disabled'},'temperature':0,'top_p':1,'stream':False,'response_format':{'type':'json_object'}}))


def pack_sources(report,tokens,statement,first,pools=(),direct=(),prompts=None,delivery_specs=(),
        coverage_reserve=OPTIONAL_REJECTION_RESERVE):
    if type(coverage_reserve) is not int or not 0<=coverage_reserve<=OPTIONAL_REJECTION_RESERVE:
        raise ValueError('coverage_reserve_out_of_bounds')
    prompts=prompts or candidate_prompts()
    rejected_only=bool(delivery_specs) and not direct and not pools and all(
        entry.get('status')=='rejected' for entry in delivery_specs)
    sources=[];ids=set();contexts=set();dropped=[];accepted=[];coverage=[]
    # Immutable prompt/schema strings belong only to this admission operation.
    # Every changed evidence set still takes every original complete budget
    # check; no serialized source-key cache is built alongside those checks.
    request_prefixes={}
    def prefix(kind):
        if kind not in request_prefixes:
            if kind in (0,1):
                contracts=request_prefixes.get('contracts')
                if contracts is None:
                    contracts=canonical(operator_contracts());request_prefixes['contracts']=contracts
                request_prefixes[kind]=(prompts[f'S{kind}']+'\n'+calculation_schema(kind)+
                    '\nOPERATOR_CONTRACTS\n'+contracts+'\n')
            elif kind=='reader':request_prefixes[kind]=prompts['reader']+'\n'+READER_SCHEMA+'\n'
            else:request_prefixes[kind]=SUBMIT_PREFIX+SUBMIT_SCHEMA+'\n'
        return request_prefixes[kind]
    def make_coverage(items):
        result=[]
        for entry in direct:
            requested=set(entry['requested']);target=entry['coordinate'];delivered=set()
            for source in items:
                loc=source.get('locator',{})
                if source['context_id']==target['context_id'] and loc.get('table_index')==target['table_index']:delivered.update(loc['rows'])
            actual=requested&delivered;missing=requested-actual
            result.append({'request_id':entry['request_id'],'request_index':int(entry['request_id'].split('-')[-1]),
                'kind':'read','mode':entry['request']['mode'],**target,
                'requested_row_ranges':intervals(requested),'delivered_row_ranges':intervals(actual),'unshown_requested_row_ranges':intervals(missing),
                'status':'complete' if not missing else 'partial' if actual else 'rejected',
                'unshown_rows_are_unknown':True,'scope_semantics_verified':False})
        for entry in delivery_specs:
            record=deepcopy(entry)
            if 'requested_candidate_contexts' in entry:
                wanted=set(entry['requested_candidate_contexts']);actual=wanted&{source['context_id'] for source in items}
                record.update(delivered_candidate_contexts=sorted(actual),unshown_candidate_contexts=sorted(wanted-actual),
                    status='complete' if wanted and actual==wanted else 'partial' if actual else 'rejected')
            result.append(record)
        return sorted(result,key=lambda x:int(x['request_id'].split('-')[-1]))
    def display(items,coverage_items=()):
        return canonical(compact_display(items,report.name,report.sha256,list(coverage_items)))
    def fits(items,coverage_items=None):
        if coverage_items is None:coverage_items=make_coverage(items)
        if len({s['context_id'] for s in items})>MAX_CONTEXTS: return False,'context_cap'
        compact=display(items,delivery_summary(coverage_items))
        # Both initial and final packs use the same empty-coverage baseline
        # plus the fixed reservation. Bounded summaries of every optional
        # request stay inside it; legal sparse ranges remain losslessly in
        # frozen program details and cannot consume already-shown evidence.
        baseline=display(items,()) if coverage_items else compact
        actual_count=tokens.count(compact)
        baseline_count=actual_count if baseline is compact else tokens.count(baseline)
        if actual_count-baseline_count>coverage_reserve:
            raise ValueError('rejection_metadata_reservation_exceeded' if rejected_only else 'coverage_metadata_reservation_exceeded')
        if max(actual_count,baseline_count+coverage_reserve)>MAX_EVIDENCE_TOKENS:
            return False,'evidence_budget'
        view={'statement':statement,'display_sha256':'0'*64,'sources':items}
        selectors=selector_display(catalog(view))
        body=model_evidence(statement,{'sources':items,'display_sha256':'0'*64,
            'model_display':compact,'model_display_sha256':digest(compact)})
        baseline_body=model_evidence(statement,{'sources':items,'display_sha256':'0'*64,
            'model_display':baseline,'model_display_sha256':digest(baseline)}) if coverage_items else body
        def request_cost(request_prefix,suffix,maximum):
            content=request_prefix+body+suffix
            actual_cost=payload_tokens(tokens,prompts,content,maximum)
            # Every distinct request remains encoded as one complete canonical
            # payload. Empty coverage makes the two bodies identical; avoid
            # rebuilding and recounting that same payload a second time.
            baseline_cost=(actual_cost if baseline_body is body else
                payload_tokens(tokens,prompts,request_prefix+baseline_body+suffix,maximum))
            if actual_cost-baseline_cost>coverage_reserve:
                raise ValueError('rejection_metadata_reservation_exceeded' if rejected_only else 'coverage_metadata_reservation_exceeded')
            return max(actual_cost,baseline_cost+coverage_reserve)
        for condition in (0,1):
            suffix='\nSELECTORS\n'+selectors
            if request_cost(prefix(condition),suffix,4096)>65536:
                return False,'complete_analysis_request_budget'
        reader_suffix='\nAVAILABLE_PHYSICAL_COORDINATES\n'+canonical(physical_availability(report,items))
        if request_cost(prefix('reader'),reader_suffix,1024)>65536:
            return False,'complete_reader_request_budget'
        submit_suffix='\nSELECTORS\n'+selectors+'\nTENTATIVE_ANALYSIS\n\nSUCCESSFUL_OUTPUTS\n'+CHECK_STATUS_SUFFIX
        # Exact immutable envelope + explicit dynamic reservation. This is not
        # a guarantee on unbounded Decimal serialization/escaped model text;
        # runtime checks the actual complete submit request before dispatch.
        if request_cost(prefix('submit'),submit_suffix,2048)+16384>65536:
            return False,'complete_submit_request_reservation'
        return True,None
    def required(bundle):
        required_ids=set(bundle.get('required_source_ids',[bundle['sources'][0]['source_id']]))
        return [s for s in bundle['sources'] if s['source_id'] in required_ids]
    def add(atom,request_id=None):
        prospective=json.loads(canonical(sources))
        changed=False
        for original in atom:
            source=json.loads(canonical(original));loc=source.get('locator',{})
            if 'table_index' in loc:
                if not report.verify_source(source):
                    raise ValueError('table_source_identity_mismatch')
                key=(source['context_id'],loc['table_index'])
                existing=next((i for i,current in enumerate(prospective)
                    if (current['context_id'],current.get('locator',{}).get('table_index'))==key),None)
                indices=set(loc['rows'])
                if existing is not None:indices.update(prospective[existing]['locator']['rows'])
                source=report.table_source(*key,table_row_closure(report,*key,indices))
                if existing is None:
                    prospective.append(source);changed=True
                elif prospective[existing]['source_id']!=source['source_id']:
                    prospective[existing]=source;changed=True
            elif source['source_id'] not in {current['source_id'] for current in prospective}:
                prospective.append(source);changed=True
        if not changed:return True
        ok,reason=fits(prospective)
        if not ok:
            dropped.append({'source_ids':[s['source_id'] for s in atom],
                'request_id':request_id,'reason':reason});return False
        sources[:]=json.loads(canonical(prospective))
        ids.clear();ids.update(s['source_id'] for s in sources)
        contexts.clear();contexts.update(s['context_id'] for s in sources)
        return True
    def add_initial(bundle):
        atom=required(bundle)
        if add(atom,bundle.get('request_id')):return True
        # If an initial table's complete known structure cannot fit, try
        # individual body rows with their complete known HTML dependencies.
        # Missing arbitrary td header semantics are never treated as certified.
        admitted=False
        for source in atom:
            loc=source.get('locator',{})
            if 'table_index' not in loc:continue
            for index in loc['rows']:
                partial=report.table_source(source['context_id'],loc['table_index'],[index])
                if add([partial],bundle.get('request_id')):admitted=True
                # A large row need not block a later smaller independent row.
        return admitted
    # Preserve reader-visible initial evidence before optional supplementary
    # admissions. Same-table windows merge into a single original-row union.
    for bundle in first:
        if add_initial(bundle):accepted.append(bundle)
    for entry in direct:
        request_id=entry['request_id']
        if not add(required(entry['full']),request_id):
            for bundle in entry['chunks']:add(required(bundle),request_id)
    for pool in pools:
        for bundle in pool:
            if add(required(bundle),bundle.get('request_id')):
                accepted.append(bundle);break
    for bundle in [b for pool in pools for b in pool]:
        if add(required(bundle),bundle.get('request_id')):accepted.append(bundle)
    for bundle in accepted:
        required_ids={s['source_id'] for s in required(bundle)}
        for source in bundle['sources']:
            if source['source_id'] not in required_ids:add([source],bundle.get('request_id'))
    coverage_details=make_coverage(sources)
    # Every admission included the complete bounded summary under the common
    # reservation. Finalization must never silently remove an initial source.
    if not fits(sources,coverage_details)[0]:raise ValueError('final_pack_budget_invariant')
    coverage=delivery_summary(coverage_details)
    shown=canonical({'report':report.name,'report_sha256':report.sha256,'sources':sources})
    model=display(sources,coverage)
    if expand_display(model)!=sources:raise ValueError('lossless_table_codec_failure')
    pack={'display':shown,'display_sha256':digest(shown),'sources':sources,'reference_tokens':tokens.count(model),
        'original_display_reference_tokens':tokens.count(shown),'model_display':model,'model_display_sha256':digest(model),
        'truncation':dropped,'order':[s['source_id'] for s in sources],
        'coverage_reserve_reference_tokens':coverage_reserve,
        'unresolved':[b['unresolved'] for b in accepted],'request_delivery':coverage,
        'request_delivery_details':coverage_details,'request_delivery_summary_policy':'bounded_counts_with_exact_frozen_program_ranges','representation':'lossless_table_arrays_v8'}
    pack['freeze_sha256']=digest(canonical(pack));return pack


def _emit(artifact_sink,event,payload):
    if artifact_sink is not None:
        # Immutable detached snapshots also unwrap production cache objects.
        # Sink errors propagate; silently losing stage evidence is not allowed.
        artifact_sink(event,freeze(json.loads(canonical(payload))))


def rejection_delivery(entry):
    # Raw reader text is isolated in trace/stage artifacts. Only program status
    # codes reach the shared answer evidence, never reader reasons or guesses.
    record={key:value for key,value in entry.items() if key not in ('request','parse_error_message')}
    request=entry.get('request')
    if isinstance(request,dict):
        if request.get('kind') in ('query','read'):record['kind']=request['kind']
        if request.get('mode') in ('neighbors','full_table','table_headers','table_rows'):
            record['mode']=request['mode']
    return record


def rejection_deliveries(validation):
    if validation and all(entry.get('reason')=='reader_request_limit_exceeded' for entry in validation):
        # Do not let an invalid oversized batch multiply model metadata. Every
        # original object/index remains in trace and immutable phase artifacts.
        records=[{'request_id':'request-0','request_index':None,'status':'rejected',
            'reason':'reader_request_limit_exceeded','rejected_request_count':len(validation),
            'request_index_range':[0,len(validation)-1],
            'status_scope':'request_validation_only','fact_completeness':'unknown'}]
    else:
        records=[rejection_delivery(entry) for entry in validation if entry['status']=='rejected']
    # Program enums and at most three indices have a small ASCII bound. Exact
    # token increments are checked for evidence and every complete request
    # against the 1024-token reservation. This byte check additionally catches
    # an accidental future free-text field before another paid call.
    encoded=canonical(records)
    if not encoded.isascii() or len(encoded.encode('ascii'))>MAX_REJECTION_COVERAGE_BYTES:
        raise ValueError('rejection_metadata_bound_exceeded')
    return records


def validate_requests(reader,temporary,report,statement):
    """Validate the whole optional batch locally before any round-two service.

    Only expected request errors become local rejections. A programming error,
    source identity failure, service stop, or budget stop still propagates.
    """
    requests=reader.get('requests')
    if not isinstance(requests,list):
        return [],[{'request_id':'request-0','request_index':None,'request':requests,
            'status':'rejected','reason':'reader_requests_list_required',
            'status_scope':'request_validation_only','fact_completeness':'unknown'}]
    visible={source['source_id']:source for source in temporary['sources']}
    valid=[];records=[]
    for index,request in enumerate(requests):
        entry={'request_id':f'request-{index}','request_index':index,'request':request,
            'status_scope':'request_validation_only','fact_completeness':'unknown'}
        reason=None;prepared=None
        if len(requests)>3:
            reason='reader_request_limit_exceeded'
        elif not isinstance(request,dict):
            reason='reader_request_object'
        elif request.get('kind')=='query':
            query=request.get('query')
            if not isinstance(query,str) or not query.strip():reason='query_string_required'
            elif query==statement:reason='identical_statement_query_not_repeated'
            else:prepared={'kind':'query','query':query}
        elif request.get('kind')=='read':
            source_id=request.get('source_id')
            source=visible.get(source_id) if isinstance(source_id,str) else None
            mode=request.get('mode')
            if source is None:reason='read_source_not_visible'
            elif mode in ('full_table','table_headers','table_rows'):
                if 'table_index' not in source['locator']:reason='table_read_requires_table'
                elif mode=='table_rows':
                    selected=request.get('rows')
                    allrows=[row['row'] for row in report.tables[source['context_id']][source['locator']['table_index']]['rows']]
                    if (not isinstance(selected,list) or not 1<=len(selected)<=32
                            or any(type(i) is not int or i not in allrows for i in selected)
                            or len(set(selected))!=len(selected)):
                        reason='bounded_physical_rows_required'
                if reason is None:
                    # Building exact local source views is also done before any
                    # query embedding. This does not contact a report service.
                    wanted,full,chunks,coordinate=table_request(report,source,request)
                    prepared={'kind':'table','requested':wanted,'full':full,
                        'chunks':chunks,'coordinate':coordinate}
            elif mode=='neighbors':
                pos=report.order.index(source['context_id'])
                prepared={'kind':'neighbors','context_ids':list(report.order[max(0,pos-2):pos+3])}
            else:reason='read_mode'
        else:reason='reader_request_schema'
        if reason is not None:
            entry.update(status='rejected',reason=reason)
        else:
            entry['status']='validated'
            valid.append({'request_id':entry['request_id'],'request_index':index,
                'request':request,'prepared':prepared})
        records.append(entry)
    return valid,records


def acquire(task,retriever,services,prompts,artifact_sink=None):
    r=services.r_condition
    services.set_context(task=task.opaque_id,R=r,S=None,round=1,batch=None,request_id=None)
    candidates,rt=retriever.retrieve(task.statement,services.embedding(task.statement),r)
    ranked,rr=retriever.rerank(candidates,task.statement,task.statement,services)
    first=retriever.bundles(ranked,r)
    temporary=pack_sources(retriever.report,retriever.tokens,task.statement,first,prompts=prompts)
    _emit(artifact_sink,'acquisition_temporary_pack',{'pack':temporary,'retrieval':rt,'rerank':rr})
    # Advertise only physical available ranges, never hidden cell contents.
    availability=physical_availability(retriever.report,temporary['sources'])
    messages=[{'role':'system','content':prompts['system']},{'role':'user','content':prompts['reader']+'\n'+READER_SCHEMA+'\n'+model_evidence(task.statement,temporary)+'\nAVAILABLE_PHYSICAL_COORDINATES\n'+canonical(availability)}]
    raw=services.llm('reader',messages,1024)
    _emit(artifact_sink,'acquisition_reader_raw',{'raw':raw,'temporary_display_sha256':temporary['display_sha256']})
    try:
        reader=parse_object(raw)
    except ValueError as exc:
        # Reader syntax is an optional acquisition failure, not evidence that
        # the report is incomplete or the claim is false. No repair call.
        reader=None;valid=[]
        validation=[{'request_id':'request-0','request_index':None,'request':raw,
            'status':'rejected','reason':'reader_parse_error',
            'parse_error_message':str(exc),'status_scope':'request_validation_only',
            'fact_completeness':'unknown'}]
        _emit(artifact_sink,'acquisition_reader_parsed',{'reader':None,
            'parse_error':{'type':type(exc).__name__,'message':str(exc)}})
    else:
        _emit(artifact_sink,'acquisition_reader_parsed',{'reader':reader})
        valid,validation=validate_requests(reader,temporary,retriever.report,task.statement)
    _emit(artifact_sink,'acquisition_request_validation',{'requests':validation})
    complements=[];direct=[];read_records=[]
    read_records=rejection_deliveries(validation)
    complement_entries=[]
    for entry in valid:
        request=entry['request'];prepared=entry['prepared'];request_id=entry['request_id']
        services.set_context(round=2,batch=None,request_id=request_id)
        if prepared['kind']=='query':
            pool,trace=retriever.retrieve(prepared['query'],services.embedding(prepared['query']),r)
            complements.append((request,pool,trace))
            complement_entries.append(entry)
        elif prepared['kind']=='table':
            direct.append({'request_id':request_id,'request':request,
                **{k:prepared[k] for k in ('requested','full','chunks','coordinate')}})
        elif prepared['kind']=='neighbors':
            complements.append((request,[Candidate(cid,0.,i) for i,cid in enumerate(prepared['context_ids'])],{'read':request}))
            complement_entries.append(entry)
    pools=[];rounds=[{'retrieval':rt,'rerank':rr}]
    if complements:
        pools,trace=second_round(retriever,complements,r,task.statement,services)
        # Original combined-pool ownership uses local complement indices. Map
        # them back to the reader's original request IDs, preserving trace links.
        for i,entry in enumerate(complement_entries):
            request_id=entry['request_id']
            for bundle in pools[i]:bundle['request_id']=request_id
            trace['requests'][i]['request_id']=request_id
            for position in trace['requests'][i]['position_ownership']:position['request_id']=request_id
        rounds.append(trace)
    # Status describes delivered candidates, never fact completeness. Freeze
    # these records inside pack admission so their full request cost is included.
    for entry,(request,pool,_) in zip(complement_entries,complements,strict=True):
        read_records.append({'request_id':entry['request_id'],'request_index':entry['request_index'],
            'kind':request['kind'],'mode':request.get('mode'),
            'requested_candidate_contexts':sorted({candidate.cid for candidate in pool}),
            'status_scope':'candidate_context_delivery_only','fact_completeness':'unknown'})
    # Protect what the reader actually saw, including formerly optional bundle
    # sources. Reusing the raw retrieval bundle list would let later direct
    # reads consume the budget before those already-shown optional sources.
    visible_first=[{'cid':source['context_id'],'sources':[source],
        'required_source_ids':[source['source_id']],
        'unresolved':'reader_visible_source;td_header_scope_semantics_not_verified'}
        for source in temporary['sources']]
    pack=pack_sources(retriever.report,retriever.tokens,task.statement,visible_first,pools,direct,prompts,read_records)
    delivery=pack['request_delivery']
    trace={'rounds':rounds,'reader':reader,'request_validation':validation,
        'temporary_display_sha256':temporary['display_sha256'],
        'stop_reason':'two_round_limit' if valid else 'optional_requests_rejected' if validation else 'reader_empty','request_delivery':delivery,
        'request_delivery_details':pack['request_delivery_details'],
        'query_delivery_semantics':'retrieved candidates only; relevance and fact completeness unverified',
        'displayed_contexts':sorted({s['context_id'] for s in pack['sources']}),'displayed_sources':pack['order']}
    _emit(artifact_sink,'acquisition_completed',{'pack':pack,'trace':trace})
    return pack,trace
