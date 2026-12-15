"""Frozen-source explanation blocks and independent calculation assembly."""
from copy import deepcopy
import json
import re
from finverify_rs.core.calculator import accounting_shape, calculate, parse_number, source_text, visible
from finverify_rs.core.data import canonical, digest, displayed_cells
from finverify_rs.core.reasoning import bind_citation, evidence_message, frozen_prompts

SPACE = r'[ \t\u00a0\u202f]'
NUMBER = re.compile(r'(?<![\w.])(?:[−－＋+\-]'+SPACE+r'*)?(?:[$£€¥]'+SPACE+r'*)?(?:[−－＋+\-]'+SPACE+r'*)?[0-9]+(?:(?:[,.]|'+SPACE+r'+)[0-9]+)*(?:[eE][+\-]?[0-9]+)?(?:'+SPACE+r'*%)?(?![\w]|[,.][0-9])')

PARAMETERS = {
    'reason': {'type':'string','description':'nonempty string','example':'explicit original interpretation required by this operation'},
    'basis': {'type':'selectors','description':'nonempty array of visible SELECTOR objects','example':[{'fragment_id':'VISIBLE_BASIS_ID'}]},
    'shape': {'type':'selectors','description':'nonempty array of visible SELECTOR objects covering complete parentheses','example':[{'fragment_id':'VISIBLE_COMPLETE_SHAPE_ID'}]},
    'exponent': {'type':'integer','description':'integer within the operation range','example':2},
    'original_unit': {'type':'string','description':'nonempty original unit interpretation','example':'thousand USD'},
    'target_unit': {'type':'string','description':'nonempty target unit interpretation','example':'USD'},
    'parameter_kind': {'type':'enum','values':['formal_integer','source_integer'],'description':'formal_integer or source_integer','example':'formal_integer'},
    'exponent_ref': {'type':'literal_id','description':'declared report_literal or claim_literal ID for source_integer','example':'exponent_literal'},
}
# This is the single operation definition used for examples and compilation.
# It describes the existing core operations; it adds no arithmetic operation.
OPERATOR_DEFINITIONS = {
    **{op:{'inputs':(2,2),'required':()} for op in ('add','subtract','multiply','divide','ratio')},
    **{op:{'inputs':(1,51),'required':()} for op in ('sum','min','max','mean','count_items')},
    'abs': {'inputs':(1,1),'required':()},
    'negate': {'inputs':(1,1),'required':('reason',)},
    'accounting_negative': {'inputs':(1,1),'required':('reason','shape')},
    'percent_to_ratio': {'inputs':(1,1),'required':('reason','basis')},
    'ratio_to_percent': {'inputs':(1,1),'required':('reason',)},
    'unit_scale10': {'inputs':(1,1),'required':('reason','basis','exponent','original_unit','target_unit'),'integer_range':(-12,12)},
    'pow_int': {'inputs':(1,1),'required':('reason','exponent','parameter_kind'),'integer_range':(-1000,1000),
                'conditional':{'parameter_kind':'source_integer','required':('exponent_ref',)}},
}
OPS = {op:(*spec['inputs'],spec['required']) for op,spec in OPERATOR_DEFINITIONS.items()}
CALC_SCHEMA = '''Return one JSON object: analysis:string, calculation_plan:null or {leaves:[{id,kind:"report_literal"|"claim_literal",fragment_id} or {id,kind:"math_constant",constant:"ZERO"|"ONE"}],nodes:[NODE],outputs:[ids]}. Each NODE is a complete node_example from OPERATOR_CONTRACTS with visible IDs substituted. All parameters are at the node top level beside id,op,inputs. Do not create a parameters object; complete examples specify the exact fields. Keep analysis concise; do not repeat evidence or compute results yourself.
Numeric leaves select visible SELECTORS number IDs. Program copies the exact original numeric slice. claim_literal selects the statement; report_literal selects report. No guessed units, scope, constants or operands. All dependencies declared, no cycles. Unused items are diagnosed and ignored; they cannot change independent outputs. Max16 outputs,50 operation units/output,800 total,2000 submitted items. A percent coefficient needs percent_to_ratio to become a ratio; parentheses need accounting_negative. All basis/shape values MUST be arrays of selector objects, never text strings. A composite_shapes fragment_id may be used only inside shape; it expands to its listed original spans and remains subject to complete physical geometry checks. Use full visible unit/percent basis or complete parentheses, not a bare number. Do not send quote/raw_text/decimal_value. Arithmetic success does not establish entity,segment,period,unit correspondence.'''
S1_FIELDS = '''Additionally return source_correspondence,necessary_checks,conflicts,gaps arrays. State only the decisive proposition and whether entity/segment, period, metric and unit correspond in the selected original sources. Record a necessary check as established, contradicted or unresolved; a successful arithmetic output establishes arithmetic only, not completeness or applicability. Empty arrays are appropriate; do not repeat analysis or create an exhaustive checklist. Missing evidence or a failed check alone does not establish contradiction.'''
SUBMIT_PREFIX = 'Submit using the source-block provenance contract below.\n'
CHECK_STATUS_SUFFIX = '\nCHECK_STATUS (program-owned)\n'
SUBMIT_SCHEMA = '''Return one JSON object {label:"entailed"|"refuted",explanation_blocks:[{relation:"supports"|"contradicts"|"context"|"unresolved",report_selections:[SELECTOR],claim_selections:[SELECTOR],output_ids:[successful output IDs],rationale_template?:string}]}.
Prefer one to three blocks. Give concise ordinary reasoning in rationale_template; dates, metric names and numerical prose are permitted. Exact selectors and executed outputs identify provenance; ordinary prose remains a model interpretation, never a program-verified fact. Optional {report:0}, {claim:0}, {output:0} placeholders refer to this block's arrays, but no numerical splitting or placeholder is required.
SELECTOR is {source_id} for a whole paragraph or displayed table context, {source_id,cell_id} for a whole table cell, {source_id,cell_id?,start,end} for an EXACT visible slice, or {fragment_id}. Whole tables provide context only; numeric operands and exact amounts use the applicable original cells/fragments. Select complete dates, headings and units as needed. Claim selections use {source_id:"claim"} or an exact claim slice; claim text is not report evidence. All report selections automatically become citations. Program alone generates citations, used_output_ids, actual check_status and formal calculation records; do not send duplicated execution fields or citation_selections.
Only successful output IDs may be offered as executed results. Never complete a failed calculation mentally or claim that arithmetic success proves all necessary checks. Explain unresolved checks without inventing scope, period or unit reconciliation. A failed check or missing evidence alone does not imply refuted. Give the best required binary judgment from the established evidence and stated gaps. Preserve conditions, modality and compound logic; check that entity/segment, period, metric and unit refer to the same proposition. Relation and rationale remain your interpretation, not certified semantic support.
Example shape (replace VISIBLE_SOURCE): {"label":"entailed","explanation_blocks":[{"relation":"supports","report_selections":[{"source_id":"VISIBLE_SOURCE"}],"claim_selections":[{"source_id":"claim"}],"output_ids":[],"rationale_template":"The disclosure concerns the same metric, period and scope."}]}.'''


def candidate_prompts():
    prompts=frozen_prompts()
    prompts['S1']='保留声明的主体、条件、否定、范围、模态和逻辑关系。只核对决定标签的命题及其原文依据：分部或主体、期间、指标、单位是否对应。将必要检查区分为已建立、相矛盾或未解决；算术成功只建立该次计算，不表示必要检查完整或业务含义成立。缺证据或计算失败本身不构成反驳，负面因素不自动代表总体下降。简短分析并提出来源明确且确有必要的计算计划，不重复叙述；本阶段不检索，结果由执行器提供。'
    return prompts


def calculation_schema(s):
    if s not in (0,1): raise ValueError('invalid_S')
    return CALC_SCHEMA + ('\n'+S1_FIELDS if s else '')


def operator_contracts():
    contracts={}
    for op,spec in OPERATOR_DEFINITIONS.items():
        lo,hi=spec['inputs'];required=spec['required']
        example={'id':'result','op':op,'inputs':['operand_'+str(i) for i in range(lo)]}
        example.update({key:deepcopy(PARAMETERS[key]['example']) for key in required})
        contract={'input_count':[lo,hi],'parameter_layout':'node_top_level',
                  'required_types':{key:PARAMETERS[key]['description'] for key in required},
                  'allowed_fields':['id','op','inputs',*required], 'node_example':example}
        if 'integer_range' in spec:contract['exponent_range']=list(spec['integer_range'])
        if 'conditional' in spec:
            condition=spec['conditional'];additional=condition['required']
            source_example=deepcopy(example);source_example['parameter_kind']=condition['parameter_kind']
            source_example.update({key:deepcopy(PARAMETERS[key]['example']) for key in additional})
            contract['conditional_required']={'when':{'parameter_kind':condition['parameter_kind']},'fields':list(additional)}
            contract['allowed_fields'].extend(additional)
            contract['source_integer_node_example']=source_example
        contracts[op]=contract
    return contracts


def operator_json_schemas():
    """Machine-readable canonical layout, generated from the compiler definition.

    The model display uses the smaller complete examples above. These schemas
    are available to offline validators without bloating every model request.
    """
    selector={'oneOf':[
        {'type':'object','required':['fragment_id'],'properties':{'fragment_id':{'type':'string','minLength':1}},'additionalProperties':False},
        {'type':'object','required':['source_id'],
         'properties':{'source_id':{'type':'string','minLength':1},'cell_id':{'type':'string','minLength':1},
                       'start':{'type':'integer','minimum':0},'end':{'type':'integer','minimum':0}},
         'dependentRequired':{'start':['end'],'end':['start']},'additionalProperties':False}]}
    schemas={}
    for op,spec in OPERATOR_DEFINITIONS.items():
        lo,hi=spec['inputs'];condition=spec.get('conditional',{})
        fields=(*spec['required'],*condition.get('required',()))
        properties={'id':{'type':'string','minLength':1},'op':{'const':op},
                    'inputs':{'type':'array','minItems':lo,'maxItems':hi,'items':{'type':'string','minLength':1}}}
        for key in fields:
            param=PARAMETERS[key];kind=param['type']
            properties[key]=({'type':'array','minItems':1,'items':deepcopy(selector)} if kind=='selectors' else
                             {'type':'integer','minimum':spec['integer_range'][0],'maximum':spec['integer_range'][1]} if kind=='integer' else
                             {'enum':param['values']} if kind=='enum' else
                             {'type':'string','minLength':1,'pattern':r'\S'} if kind=='string' else {'type':'string','minLength':1})
        schema={'type':'object','required':['id','op','inputs',*spec['required']],
                'properties':properties,'additionalProperties':False}
        if condition:
            schema.update({'if':{'properties':{'parameter_kind':{'const':condition['parameter_kind']}}},
                           'then':{'required':list(condition['required'])},
                           'else':{'not':{'anyOf':[{'required':[key]} for key in condition['required']]}}})
        schemas[op]=schema
    return schemas


def normalize_node(node,by_id):
    """Normalize only declared fields, retaining the exact original separately.

    Duplicate top/nested fields are rejected even when equal. Missing parameters,
    units, sources or operands are never inferred. Unknown nodes are not rewritten
    into fictitious operators: the candidate execution adapter rejects them.
    """
    normalized=deepcopy(node);issues=[];moved=[]
    op=node.get('op');spec=OPERATOR_DEFINITIONS.get(op) if isinstance(op,str) else None
    def issue(code,**details):issues.append({'code':code,**details})
    if spec is None:
        issue('unknown_operation',submitted=deepcopy(op))
        return normalized,issues,moved
    required=spec['required'];conditional=spec.get('conditional',{})
    allowed=set(required)|set(conditional.get('required',()))
    extra=sorted(set(node)-{'id','op','inputs','parameters'}-allowed)
    if extra:issue('unknown_node_fields',fields=extra)
    if 'parameters' in normalized:
        nested=normalized.pop('parameters')
        if not isinstance(nested,dict):issue('parameter_layout_object_required')
        else:
            extra=sorted(set(nested)-allowed)
            if extra:issue('unknown_parameter_fields',fields=extra)
            for key in sorted(set(nested)&allowed):
                if key in normalized:issue('parameter_field_conflict',field=key)
                else:normalized[key]=deepcopy(nested[key]);moved.append(key)
    args=normalized.get('inputs');lo,hi=spec['inputs']
    if not isinstance(args,list) or not lo<=len(args)<=hi:
        issue('invalid_input_arity',expected=[lo,hi])
    elif any(not isinstance(arg,str) or arg not in by_id for arg in args):
        issue('undeclared_input')
    conditional_required=conditional.get('required',()) if normalized.get('parameter_kind')==conditional.get('parameter_kind') else ()
    for key in (*required,*conditional_required):
        if key not in normalized:
            issue('missing_parameter',field=key);continue
        value=normalized[key];kind=PARAMETERS[key]['type']
        valid=(isinstance(value,str) and bool(value.strip()) if kind=='string' else
               isinstance(value,list) and bool(value) and all(isinstance(ref,dict) for ref in value) if kind=='selectors' else
               type(value) is int if kind=='integer' else
               isinstance(value,str) and value in PARAMETERS[key]['values'] if kind=='enum' else
               isinstance(value,str) and value in by_id and by_id[value].get('kind') in ('report_literal','claim_literal'))
        if not valid:issue('invalid_parameter_type',field=key)
        elif kind=='integer' and not spec['integer_range'][0]<=value<=spec['integer_range'][1]:
            issue('parameter_out_of_range',field=key,allowed=list(spec['integer_range']))
    if conditional and normalized.get('parameter_kind')!=conditional['parameter_kind']:
        for key in conditional['required']:
            if key in normalized:issue('unexpected_parameter',field=key)
    return normalized,issues,moved


def compact_display(sources,report=None,report_sha256=None,coverage=None):
    """Lossless table codec. Original text, geometry, tags, attrs all survive."""
    shown=[]
    columns=['cell_id','row','column','rowspan','colspan','text','tag','attributes']
    for source in sources:
        entry=json.loads(canonical(source))
        if 'table_index' in source.get('locator',{}):
            rows=[json.loads(line) for line in source['text'].splitlines()]
            # Only encode known row/cell layouts; future extra fields stay original.
            if all(set(row)=={'row','cells','explicit_header'} and all(set(c)==set(columns) for c in row['cells']) for row in rows):
                entry.pop('text')
                entry['physical_rows']=[[row['row'],row['explicit_header'],[[cell[k] for k in columns] for cell in row['cells']]] for row in rows]
        shown.append(entry)
    return {'report':report,'report_sha256':report_sha256,'cell_columns':columns,'row_columns':['row','explicit_header','cells'],'sources':shown, 'coverage':coverage or []}


def expand_display(display):
    decoded=json.loads(display); sources=[]
    for source in decoded['sources']:
        source=deepcopy(source)
        if 'physical_rows' in source:
            rows=[{'row':ri,'explicit_header':header,'cells':[dict(zip(decoded['cell_columns'],cell,strict=True)) for cell in cells]} for ri,header,cells in source.pop('physical_rows')]
            source['text']='\n'.join(canonical(row) for row in rows)
        sources.append(source)
    return sources


def model_evidence(statement,pack):
    if 'model_display' in pack:
        display=pack['model_display']
        if digest(display)!=pack['model_display_sha256'] or expand_display(display)!=pack['sources']: raise ValueError('compact_display_divergence')
    else:
        display=canonical(compact_display(pack['sources']))
    return 'STATEMENT\n'+statement+'\nDISPLAY_SHA256\n'+pack['display_sha256']+'\nEVIDENCE (lossless physical rows; columns described in JSON)\n'+display


def selector_display(fragments):
    # Locations map into evidence already shown. Only short number/shape slices
    # repeat; remove paragraph chunks and repeated object keys/source metadata.
    display={'columns':['fragment_id','source_id','cell_id','start','end','kind','text'],
        'fragments':[[fid,f['ref']['source_id'],f['ref'].get('cell_id'),f['ref']['start'],f['ref']['end'],f['kind'],f['text']] for fid,f in fragments.items() if 'ref' in f]}
    combined=[{'fragment_id':fid,'kind':f['kind'],'refs':deepcopy(f['refs']),'text':f['text']}
              for fid,f in fragments.items() if 'refs' in f]
    if combined:display['composite_shapes']=combined
    return canonical(display)

EN_NUMBER=r'(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion|half|halves|quarter|quarters|dozen|double|doubled|twice|triple|tripled|thrice)'
# Detect explicit finite quantity/assertion forms; standalone units, pronouns and
# counts of propositions are not financial numerical values. Not semantic proof.
NUMERIC_WORDS=re.compile(r'(?i)\b(?:derived|computed|equals|total|sum|ratio|percentage|amount|revenue|profit|loss|value|result)\s*(?:is|was|of|to|equals|=|:)?\s*(?:a\s+)?(?:(?:negative|positive|minus|plus)\s+)?'+EN_NUMBER+r'\b|\b'+EN_NUMBER+r'\s+(?:dollars?|USD|euros?|months?|years?|percent|percentage|million|billion|trillion)\b|[零〇一二三四五六七八九十百千万亿]{2,}|百分之|[零〇一二三四五六七八九十百千万亿]+(?:元|美元|倍|个|项|年|月|日|题|次|％)|(?:等于|合计|总计|结果为|数值为)\s*[零〇一二三四五六七八九十百千万亿]+|(?<![\u3400-\u9fff])[零〇一二三四五六七八九十百千万亿]+(?![\u3400-\u9fff])|％')



class SubmissionContractError(ValueError):
    """A rejected submission, with all discovered contractual diagnostics."""
    def __init__(self,diagnostics,phase='validation'):
        self.diagnostics=json.loads(canonical(diagnostics))
        self.phase=phase
        super().__init__(self.diagnostics[0]['code'] if self.diagnostics else 'submission_contract_error')


def diagnostic(path,code,**details):
    return {'path':path,'code':code,'category':'contract','semantic_support':None,**details}


def literal_diagnostics(text,path,offset=0):
    if not isinstance(text,str): return [diagnostic(path,'rationale_text_required')]
    diagnostics=[]
    # This compatibility guard remains finite and is not extended with observed
    # answer phrases. Primary facts travel as whole frozen selections instead.
    for index,char in enumerate(text):
        if char.isnumeric() and not ('\u3400'<=char<='\u9fff' or char=='〇'):
            diagnostics.append(diagnostic(path,'unbound_explanation_number',start=offset+index,end=offset+index+1,text=char))
    for match in NUMERIC_WORDS.finditer(text):
        diagnostics.append(diagnostic(path,'unbound_explanation_number',start=offset+match.start(),end=offset+match.end(),text=match.group()))
    return diagnostics


def failed_disclosure(computation):
    failed=[{'output_id':o['id'],'error':o.get('error')} for o in computation.get('outputs',[]) if o['status']!='ok']
    if not failed and computation.get('status') in ('error','partial_error'):
        failed=[{'scope':'plan','error':computation.get('error','unverified_calculation_plan')}]
    return (' [Unverified calculation checks: '+canonical(failed)+'. Failure alone does not establish refutation.]') if failed else ''


def render_explanation(parts,view,fragments,computation,*,collect=False,context_citations=False):
    """Legacy parts input, retained without repairing the supplied body."""
    if not isinstance(parts,list) or not 1<=len(parts)<=80:
        errors=[diagnostic('explanation_parts','explanation_parts_required')]
        if collect:return '',[],[],errors
        raise SubmissionContractError(errors)
    successful={o['id']:o for o in computation.get('outputs',[]) if o['status']=='ok'}
    text=[]; used=[]; provenance=[];diagnostics=[]
    for index,part in enumerate(parts):
        path=f'explanation_parts[{index}]'
        if not isinstance(part,dict) or len(part)!=1:
            diagnostics.append(diagnostic(path,'invalid_explanation_part'));continue
        key,value=next(iter(part.items()))
        if key=='text':
            errors=literal_diagnostics(value,path+'.text');diagnostics.extend(errors)
            if not errors or collect:
                if isinstance(value,str):text.append(value)
        elif key=='output_id':
            if not isinstance(value,str) or value not in successful:
                diagnostics.append(diagnostic(path+'.output_id','failed_or_unknown_explanation_output',submitted=value));continue
            text.append(successful[value]['value']); used.append(value)
            provenance.append({'kind':'derived','output_id':value,'value':successful[value]['value']})
        elif key in ('report_selection','claim_selection'):
            try:
                ref,quote=resolve_evidence(value,view,fragments,citation=key=='report_selection',context=context_citations)
                if key=='claim_selection' and ref['source_id']!='claim': raise ValueError('claim_explanation_origin')
            except (ValueError,KeyError,TypeError) as exc:
                diagnostics.append(diagnostic(path+'.'+key,str(exc),submitted=value));continue
            text.append(quote if key=='report_selection' else '[statement asserts: '+quote+']')
            provenance.append({'kind':'report' if key=='report_selection' else 'claim','ref':ref,'quote':quote})
        else:diagnostics.append(diagnostic(path,'unknown_explanation_part',submitted_key=key))
    if not ''.join(text).strip():diagnostics.append(diagnostic('explanation_parts','empty_explanation'))
    if diagnostics and not collect:raise SubmissionContractError(diagnostics)
    text.append(failed_disclosure(computation))
    result=(''.join(text),list(dict.fromkeys(used)),provenance)
    return (*result,diagnostics) if collect else result


RELATIONS={'supports':'Evidence offered in support of the statement.',
    'contradicts':'Evidence offered as a contradiction of the statement.',
    'context':'Context relevant to interpreting the statement.',
    'unresolved':'An unresolved correspondence or limitation.'}
PLACEHOLDER=re.compile(r'\{(report|claim|output):([0-9]+)\}')


def render_rationale(template,references,path,*,retain_invalid=False):
    """Substitute explicit positional slots only; never locate or infer a fact."""
    if not isinstance(template,str) or not template.strip():
        return '',[diagnostic(path,'rationale_text_required')]
    if len(template)>4000:return '',[diagnostic(path,'rationale_length_limit')]
    diagnostics=[];rendered=[];start=0
    for match in PLACEHOLDER.finditer(template):
        literal=template[start:match.start()]
        diagnostics.extend(literal_diagnostics(literal,path,start))
        if '{' in literal or '}' in literal:diagnostics.append(diagnostic(path,'invalid_rationale_placeholder',start=start,end=match.start()))
        rendered.append(literal)
        kind,index=match.group(1),int(match.group(2))
        values=references[kind]
        if index>=len(values) or values[index] is None:
            diagnostics.append(diagnostic(path,'unknown_rationale_reference',start=match.start(),end=match.end(),placeholder=match.group()))
            if retain_invalid:rendered.append('[Unverified reference '+match.group()+']')
        else:rendered.append(values[index])
        start=match.end()
    literal=template[start:]
    diagnostics.extend(literal_diagnostics(literal,path,start))
    if '{' in literal or '}' in literal:diagnostics.append(diagnostic(path,'invalid_rationale_placeholder',start=start,end=len(template)))
    rendered.append(literal)
    return ''.join(rendered),diagnostics


def render_blocks(blocks,view,fragments,computation,*,collect=False,context_citations=False):
    """Render selected complete facts independently of their semantic validity."""
    if not isinstance(blocks,list) or not 1<=len(blocks)<=16:
        errors=[diagnostic('explanation_blocks','explanation_blocks_required')]
        if collect:return None,[],[],[],errors
        raise SubmissionContractError(errors)
    successful={o['id']:o for o in computation.get('outputs',[]) if o['status']=='ok'}
    diagnostics=[];rendered=[];used=[];provenance=[];report_selections=[];count=0
    for index,block in enumerate(blocks):
        path=f'explanation_blocks[{index}]'
        if not isinstance(block,dict):diagnostics.append(diagnostic(path,'explanation_block_object_required'));continue
        allowed={'relation','report_selections','claim_selections','output_ids','rationale_template'}
        for key in block.keys()-allowed:diagnostics.append(diagnostic(path+'.'+key,'unexpected_explanation_block_field'))
        relation=block.get('relation')
        if not isinstance(relation,str) or relation not in RELATIONS:
            diagnostics.append(diagnostic(path+'.relation','invalid_explanation_relation'))
        references={'report':[],'claim':[],'output':[]};local=[]
        for field,kind in (('report_selections','report'),('claim_selections','claim')):
            selections=block.get(field)
            if not isinstance(selections,list) or len(selections)>16:
                diagnostics.append(diagnostic(path+'.'+field,'explanation_selection_array_required'));continue
            count+=len(selections)
            for position,selection in enumerate(selections):
                references[kind].append(None)
                try:
                    ref,quote=resolve_evidence(selection,view,fragments,citation=kind=='report',context=context_citations)
                    if kind=='claim' and ref['source_id']!='claim':raise ValueError('claim_explanation_origin')
                    if not quote:raise ValueError('empty_explanation_selection')
                except (ValueError,KeyError,TypeError) as exc:
                    diagnostics.append(diagnostic(f'{path}.{field}[{position}]',str(exc),submitted=selection));continue
                references[kind][-1]=quote
                local.append(('Report: ' if kind=='report' else 'Statement asserts: ')+json.dumps(quote,ensure_ascii=False)+'.')
                provenance.append({'kind':kind,'block':index,'selection_index':position,'ref':ref,'quote':quote,'semantic_support':None})
                if kind=='report':report_selections.append({'selection':selection,'path':f'{path}.{field}[{position}]'})
        outputs=block.get('output_ids')
        if not isinstance(outputs,list) or len(outputs)>16:
            diagnostics.append(diagnostic(path+'.output_ids','explanation_output_array_required'));outputs=[]
        count+=len(outputs);seen=set()
        for position,identifier in enumerate(outputs):
            references['output'].append(None)
            if not isinstance(identifier,str) or identifier not in successful:
                diagnostics.append(diagnostic(f'{path}.output_ids[{position}]','failed_or_unknown_explanation_output',submitted=identifier));continue
            if identifier in seen:diagnostics.append(diagnostic(f'{path}.output_ids[{position}]','duplicate_explanation_output'))
            seen.add(identifier);output=successful[identifier]
            references['output'][-1]=output['value'];used.append(identifier)
            local.append('Executed result '+json.dumps(identifier,ensure_ascii=False)+': '+output['value']+'.')
            provenance.append({'kind':'derived','block':index,'output_id':identifier,'value':output['value'],'semantic_support':None})
        if relation in ('supports','contradicts') and not any(value is not None for value in references['report']+references['output']):
            diagnostics.append(diagnostic(path,'relation_requires_report_or_successful_output'))
        if not local:diagnostics.append(diagnostic(path,'empty_explanation_block'))
        if 'rationale_template' in block:
            rationale,errors=render_rationale(block['rationale_template'],references,path+'.rationale_template',retain_invalid=context_citations)
            diagnostics.extend(errors)
            if rationale:local.append(('Model rationale (not program verified): ' if context_citations else '')+rationale)
        rendered.append(' '.join([RELATIONS.get(relation,'') if isinstance(relation,str) else '',*local]).strip())
    if count>80:diagnostics.append(diagnostic('explanation_blocks','explanation_reference_limit'))
    result=('\n\n'.join(rendered)+failed_disclosure(computation),list(dict.fromkeys(used)),provenance,report_selections)
    if collect:return (*result,diagnostics)
    if diagnostics:raise SubmissionContractError(diagnostics)
    return result


def parse_object(raw):
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError('duplicate_json_key')
            result[key]=value
        return result
    def nonfinite(token): raise ValueError('nonfinite_json')
    text=raw.strip()
    if text.startswith('```'):
        match=re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```',text,re.S)
        if not match: raise ValueError('invalid_json_fence')
        text=match.group(1)
    value=json.loads(text,object_pairs_hook=unique,parse_constant=nonfinite)
    if not isinstance(value,dict): raise ValueError('json_object_required')
    return value


def catalog(view):
    """Only exact slices of displayed original text, indexed identically for both S."""
    fragments = {}
    def add(ref, a, b, kind):
        key = f'f{len(fragments):05d}'
        resolved = {**ref, 'start':a, 'end':b}
        fragments[key] = {'fragment_id':key,'ref':resolved,'text':visible(resolved,view),'kind':kind}
    entries = [({'source_id':'claim'},view['statement'],False)]
    for source in view['sources']:
        if 'table_index' in source.get('locator',{}):
            entries += [({'source_id':source['source_id'],'cell_id':c['cell_id']},c['text'],False) for c in displayed_cells(source)]
        else:
            entries.append(({'source_id':source['source_id']},source['text'],True))
    for ref,text,paragraph in entries:
        for match in NUMBER.finditer(text): add(ref,match.start(),match.end(),'number')
        for match in re.finditer(r'\([^()\n]*[0-9][^()\n]*\)',text): add(ref,match.start(),match.end(),'shape')
    # A composite short ID exposes original spans only; core accounting_shape
    # remains the authority for complete geometry and numeric parentheses.
    rows={};conflicts=set()
    for source in view['sources']:
        loc=source.get('locator',{})
        if 'table_index' not in loc:continue
        for cell in displayed_cells(source):
            identity=(source.get('report'),source.get('report_sha256'),source.get('context_id'),
                      loc.get('html_entry'),loc.get('table_index'),cell['row'])
            row=rows.setdefault(identity,{})
            previous=row.setdefault(cell['cell_id'],(source,cell))
            if previous[1]!=cell:conflicts.add(identity)
    seen=set()
    for identity,row in rows.items():
        if identity in conflicts:continue
        cells=sorted(row.values(),key=lambda pair:pair[1]['column'])
        text=''.join(cell['text'] for _,cell in cells);positions=[];offset=0
        for source,cell in cells:
            positions.append((offset,offset+len(cell['text']),source,cell));offset+=len(cell['text'])
        for match in re.finditer(r'\([^()\n]*[0-9][^()\n]*\)',text):
            spans=[(a,b,source,cell) for a,b,source,cell in positions
                   if (a<match.end() and b>match.start()) or (a==b and match.start()<a<match.end())]
            if len(spans)<2:continue
            refs=[{'source_id':source['source_id'],'cell_id':cell['cell_id'],
                   'start':max(match.start(),a)-a,'end':min(match.end(),b)-a} for a,b,source,cell in spans]
            # Require one real number selector wholly contained in this shape.
            for fragment in list(fragments.values()):
                if fragment['kind']!='number':continue
                literal_ref=fragment['ref']
                if not any(ref['source_id']==literal_ref['source_id'] and ref['cell_id']==literal_ref.get('cell_id') and
                           ref['start']<=literal_ref['start']<literal_ref['end']<=ref['end'] for ref in refs):continue
                literal={'kind':'report_literal','ref':literal_ref,'raw_text':fragment['text'],
                         'parse_rule':'grouped_comma_decimal_dot' if ',' in fragment['text'] else 'plain_decimal_dot'}
                try:
                    value,parsed=parse_number(literal['raw_text'],literal['parse_rule'])
                    if value<0 or parsed['core'].startswith('-'):continue
                    accounting_shape({'shape':refs,'reason':'original complete parentheses'},literal,view)
                except (ValueError,KeyError,TypeError,StopIteration):continue
                key=canonical(refs)
                if key not in seen:
                    fid=f'g{len(seen):05d}';seen.add(key)
                    fragments[fid]={'fragment_id':fid,'refs':refs,'text':match.group(),'kind':'shape'}
                break
    return fragments


def resolve(selection,view,fragments,*,citation=False):
    if not isinstance(selection,dict): raise ValueError('selector_not_object')
    if 'fragment_id' in selection:
        if set(selection)!={'fragment_id'} or not isinstance(selection['fragment_id'],str) or selection['fragment_id'] not in fragments:
            raise ValueError('invalid_fragment_selector')
        if 'refs' in fragments[selection['fragment_id']]:raise ValueError('composite_shape_requires_shape_parameter')
        ref=deepcopy(fragments[selection['fragment_id']]['ref'])
    else:
        if set(selection)-{'source_id','cell_id','start','end'}: raise ValueError('unexpected_selector_fields')
        ref=deepcopy(selection)
        text=source_text(ref,view)
        if 'start' not in ref and 'end' not in ref: ref.update(start=0,end=len(text))
    text=visible(ref,view)
    if citation and (ref['source_id']=='claim' or not text): raise ValueError('invalid_report_citation')
    return ref,text


def resolve_parameter_selection(selection,field,view,fragments):
    if isinstance(selection,dict) and set(selection)=={'fragment_id'}:
        fragment=fragments.get(selection['fragment_id']) if isinstance(selection['fragment_id'],str) else None
        if fragment is not None and 'refs' in fragment:
            if field!='shape':raise ValueError('composite_shape_requires_shape_parameter')
            refs=deepcopy(fragment['refs'])
            for ref in refs:visible(ref,view)
            return refs
    return [resolve(selection,view,fragments)[0]]


def resolve_evidence(selection,view,fragments,*,citation=False,context=False):
    """Permit a displayed table as context without relaxing numeric binding.

    Only the exact whole-source selector gets this treatment. Arbitrary offsets
    into table JSON, wrong cells and numeric operands still use strict resolve.
    """
    if context and isinstance(selection,dict) and set(selection)=={'source_id'}:
        source=next((s for s in view['sources'] if s['source_id']==selection['source_id']),None)
        if source is not None and 'table_index' in source.get('locator',{}):
            rows=json.loads('['+','.join(source['text'].splitlines())+']')
            text='\n'.join(' | '.join(c['text'] for c in row['cells']) for row in rows)
            if not text.strip():raise ValueError('empty_explanation_selection')
            return {'source_id':source['source_id'],'context_only':True},text
    return resolve(selection,view,fragments,citation=citation)


def dependency_closure(identifier,by_id,node_ids):
    reached=set();pending=[identifier]
    while pending:
        current=pending.pop()
        if current in reached or current not in by_id:continue
        reached.add(current)
        if current in node_ids:
            node=by_id[current];args=node.get('inputs',[])
            if isinstance(args,list):pending.extend(arg for arg in args if isinstance(arg,str) and arg in by_id)
            ref=node.get('exponent_ref')
            if node.get('parameter_kind')=='source_integer' and isinstance(ref,str) and ref in by_id:pending.append(ref)
    return reached


def operation_cost(node):
    args=node.get('inputs',[])
    count=len(args) if isinstance(args,list) and 1<=len(args)<=51 and all(isinstance(arg,str) for arg in args) else 0
    op=node.get('op')
    if op in ('sum','min','max','mean'):return max(1,count-1)+(op=='mean')
    if op=='count_items':return max(1,count)
    if op=='unit_scale10':return 2
    return 1


def compile_plan(plan,view,fragments):
    if plan is None: return None,[]
    errors=[]
    try:
        if not isinstance(plan,dict) or set(plan)!={'leaves','nodes','outputs'}: raise ValueError('plan_fields')
        leaves,nodes,outputs=plan['leaves'],plan['nodes'],plan['outputs']
        if not all(isinstance(x,list) for x in (leaves,nodes,outputs)) or not 1<=len(outputs)<=16: raise ValueError('plan_arrays_or_outputs')
        if len(leaves)+len(nodes)>2000: raise ValueError('plan_item_budget')
        compiled=deepcopy(plan); by_id={}
        for item in leaves+nodes:
            if not isinstance(item,dict) or not isinstance(item.get('id'),str) or not item['id'] or item['id'] in by_id: raise ValueError('duplicate_or_invalid_id')
            by_id[item['id']]=item
        if any(not isinstance(x,str) or x not in by_id for x in outputs) or len(set(outputs))!=len(outputs): raise ValueError('undeclared_or_duplicate_output')
        diagnostics=[];compiler_errors={};normalization_trace=[]
        def reject(identifier,category,code,**details):
            error={'id':identifier,'category':category,'code':code,**details}
            compiler_errors.setdefault(identifier,[]).append(error)
            diagnostics.append(identifier+':'+category+':'+code+((':'+str(details['field'])) if 'field' in details else ''))
        for i,leaf in enumerate(leaves):
            try:
                if leaf.get('kind')=='math_constant':
                    if set(leaf)!={'id','kind','constant'} or leaf['constant'] not in ('ZERO','ONE'): raise ValueError('invalid_math_constant')
                    continue
                if set(leaf)!={'id','kind','fragment_id'} or leaf.get('kind') not in ('report_literal','claim_literal'): raise ValueError('literal_fields')
                if not isinstance(leaf['fragment_id'],str):raise ValueError('number_fragment_required')
                fragment=fragments.get(leaf['fragment_id'])
                if fragment is None or fragment['kind']!='number': raise ValueError('number_fragment_required')
                ref,raw=resolve({'fragment_id':leaf['fragment_id']},view,fragments)
                if (ref['source_id']=='claim') != (leaf['kind']=='claim_literal'): raise ValueError('literal_origin_mismatch')
                rule='grouped_comma_decimal_dot' if ',' in raw else 'plain_decimal_dot'
                value,_=parse_number(raw,rule)
                compiled['leaves'][i]={'id':leaf['id'],'kind':leaf['kind'],'ref':ref,'raw_text':raw,'parse_rule':rule,'decimal_value':str(value)}
            except (ValueError,KeyError,TypeError) as exc:
                category='literal_contract' if str(exc) in ('invalid_math_constant','literal_fields','number_fragment_required') else 'source_reference'
                reject(leaf['id'],category,str(exc))
                # Never substitute a value. The adapter rejects dependent output
                # closures before core; the exact original selector is retained.
                compiled['leaves'][i]={'id':leaf['id'],'kind':'invalid_selector',
                    'compiler_error':str(exc),'original_request':deepcopy(leaf)}
        normalized_nodes=[]
        for i,node in enumerate(nodes):
            normalized,issues,moved=normalize_node(node,by_id)
            normalized_nodes.append(normalized)
            compiled['nodes'][i]=deepcopy(normalized)
            for issue in issues:
                code=issue['code'];category=('operator_contract' if code=='unknown_operation' else
                    'graph_contract' if code in ('invalid_input_arity','undeclared_input') else 'parameter_contract')
                reject(node['id'],category,**issue)
            record={'id':node['id'],'original_request':deepcopy(node),'normalized_request':deepcopy(normalized),
                    'moved_from_parameters':moved,'issues':deepcopy(issues),'resolved_selections':{}}
            for field in ('basis','shape'):
                if field in normalized and not issues:
                    try:
                        resolved=[]
                        for sel in normalized[field]:resolved.extend(resolve_parameter_selection(sel,field,view,fragments))
                        compiled['nodes'][i][field]=resolved
                        record['resolved_selections'][field]=deepcopy(resolved)
                    except (ValueError,KeyError,TypeError) as exc:
                        reject(node['id'],'source_reference',str(exc),field=field)
            normalization_trace.append(record)
        # Closure must see normalized source_integer.exponent_ref as a dependency.
        normalized_by_id={item['id']:item for item in leaves+normalized_nodes}
        node_ids={n['id'] for n in nodes}
        reached=set()
        for output in outputs:reached.update(dependency_closure(output,normalized_by_id,node_ids))
        unused=sorted(set(by_id)-reached)
        if unused: diagnostics.append('unused_items:'+canonical(unused))
        compiled['leaves']=[leaf for leaf in compiled['leaves'] if leaf['id'] in reached]
        compiled['nodes']=[node for node in compiled['nodes'] if node['id'] in reached]
        return {'display_sha256':view['display_sha256'],**compiled,
                'original_plan_sha256':digest(canonical(plan)), 'normalization_trace':normalization_trace,
                'compiler_errors':compiler_errors},diagnostics
    except (ValueError,TypeError,KeyError,RecursionError) as exc:
        errors.append(str(exc))
        return None,errors


def execute_plan(plan,view,fragments):
    compiled,errors=compile_plan(plan,view,fragments)
    if compiled is None and errors:
        ids=plan.get('outputs',[]) if isinstance(plan,dict) else []
        ids=[x for x in ids if isinstance(x,str)] if isinstance(ids,list) else []
        result={'status':'error','error':'plan_contract:'+errors[0],'outputs':[{'id':x,'status':'error','error':'plan_contract:'+errors[0],'value':None,'sources':[]} for x in ids],'nodes':[],'bindings':[]}
    elif compiled is None:result=calculate(None,view)
    else:
        by_id={item['id']:item for item in compiled['leaves']+compiled['nodes']}
        node_ids={node['id'] for node in compiled['nodes']}
        total=sum(operation_cost(node) for node in compiled['nodes'])
        if total>800:
            result={'status':'error','error':'budget_exceeded','outputs':[{'id':identifier,'status':'error','error':'budget_exceeded','value':None,'sources':[]} for identifier in compiled['outputs']], 'nodes':[],'bindings':[],'operation_units':0}
        else:
            returned=[];all_nodes={};all_bindings={};executed_cost=0
            for identifier in compiled['outputs']:
                closure=dependency_closure(identifier,by_id,node_ids)
                local_nodes=[node for node in compiled['nodes'] if node['id'] in closure]
                cost=sum(operation_cost(node) for node in local_nodes)
                if cost>50:
                    output={'id':identifier,'status':'error','error':'budget_exceeded','value':None,'sources':[]}
                    returned.append(output);continue
                rejected=[error for item_id,issues in compiled['compiler_errors'].items() if item_id in closure for error in issues]
                if rejected:
                    # Invalid contracts never reach core under a fictitious op.
                    # An output with a rejected dependency retains that root cause.
                    direct=compiled['compiler_errors'].get(identifier,[])
                    primary=direct[0] if direct else None
                    error_code=(primary['category']+':'+primary['code']+
                                ((':'+str(primary['field'])) if 'field' in primary else '')) if primary else 'dependency_error'
                    output={'id':identifier,'status':'error','error':error_code,'value':None,'sources':[],
                            'failure_class':primary['category'] if primary else 'dependency',
                            'root_causes':deepcopy(rejected),
                            'trace':{'stage':'candidate_compile_rejected','not_executed':True,
                                     'dependency_ids':sorted(closure)}}
                    returned.append(output);all_nodes.setdefault(identifier,output)
                    continue
                local={'display_sha256':view['display_sha256'],'leaves':[leaf for leaf in compiled['leaves'] if leaf['id'] in closure], 'nodes':local_nodes,'outputs':[identifier]}
                branch=calculate(local,view)
                annotate_execution_failures(branch,by_id,node_ids)
                returned.extend(branch['outputs'])
                executed_cost+=branch.get('operation_units',0)
                for node in branch.get('nodes',[]):all_nodes.setdefault(node['id'],node)
                for binding in branch.get('bindings',[]):all_bindings.setdefault(canonical(binding),binding)
            failed=[output for output in returned if output['status']!='ok']
            result={'status':'ok' if not failed else 'partial_error' if len(failed)<len(returned) else 'error',
                **({'error':failed[0]['error']} if failed else {}),'display_sha256':view['display_sha256'],
                'outputs':returned,'nodes':list(all_nodes.values()),'bindings':list(all_bindings.values()),
                'operation_units':executed_cost,'unique_operation_units':total,
                'execution_strategy':'independent_output_dependency_closures',
                'compiler_errors':deepcopy(compiled['compiler_errors'])}

    return compiled,result,errors


def execution_failure_category(code):
    if code=='dependency_error':return 'dependency'
    if code in ('source_not_visible','invalid_interpretation_shape','raw_text_mismatch','quote_mismatch',
                'binding_no_match','binding_ambiguous_match','empty_binding_text','partial_binding_span'):
        return 'source_reference'
    if code in ('invalid_parameter','unknown_operation'):return 'parameter_contract' if code=='invalid_parameter' else 'operator_contract'
    if code in ('cycle','invalid_graph'):return 'graph_contract'
    if code=='budget_exceeded':return 'budget'
    return 'arithmetic_or_literal'


def annotate_execution_failures(branch,by_id,node_ids):
    """Add causal diagnostics without changing any core value/error/trace."""
    failed={item['id']:item for item in branch.get('nodes',[]) if item['status']!='ok'}
    for output in branch.get('outputs',[]):
        if output['status']!='ok':failed.setdefault(output['id'],output)
    roots={identifier:{'id':identifier,'category':execution_failure_category(item.get('error')),
                       'code':item.get('error'),'stage':'core_execution'}
           for identifier,item in failed.items() if item.get('error')!='dependency_error'}
    for identifier,item in failed.items():
        scope=dependency_closure(identifier,by_id,node_ids)
        item['failure_class']=execution_failure_category(item.get('error'))
        item['root_causes']=[deepcopy(root) for root_id,root in roots.items() if root_id in scope]


def formal_records(computation):
    return [{'output_id':o['id'],'result':o['value'],'expression':canonical(o.get('trace',{})),
             'operand_sources':deepcopy(o.get('sources',[]))} for o in computation.get('outputs',[]) if o['status']=='ok']


def validate_legacy_submission(raw_answer,view,fragments,computation):
    """Validate every available final field; no invalid answer is assembled."""
    diagnostics=[];records=formal_records(computation)
    status=[{'output_id':o['id'],'status':o['status'],'error':o.get('error')} for o in computation.get('outputs',[])]
    if raw_answer.get('label') not in ('entailed','refuted'):
        diagnostics.append(diagnostic('label','final_schema'))
    primary='explanation_blocks' in raw_answer
    protocol='source_blocks_v8' if primary else 'legacy_parts'
    allowed={'label','explanation_blocks','citation_selections','used_output_ids','check_status'} if primary else {'label','explanation_parts','citation_selections','used_output_ids','check_status'}
    for key in raw_answer.keys()-allowed:diagnostics.append(diagnostic(key,'unexpected_final_field'))
    explanation=None;rendered_ids=[];provenance=[];auto_selections=[]
    try:
        if primary:
            explanation,rendered_ids,provenance,auto_selections,render_errors=render_blocks(raw_answer.get('explanation_blocks'),view,fragments,computation,collect=True)
            diagnostics.extend(render_errors)
        else:
            explanation,rendered_ids,provenance=render_explanation(raw_answer.get('explanation_parts'),view,fragments,computation)
    except SubmissionContractError as exc:diagnostics.extend(exc.diagnostics)
    selections=raw_answer.get('citation_selections',[] if primary else None)
    if not isinstance(selections,list) or len(selections)>80:
        diagnostics.append(diagnostic('citation_selections','final_selection_schema'));selections=[]
    requested=auto_selections+[{'selection':selection,'path':f'citation_selections[{i}]'} for i,selection in enumerate(selections)]
    citation_checks=[];citations=[];source_map={x['source_id']:x for x in view['sources']};seen=set()
    for item in requested:
        selection=item['selection']
        try:
            ref,text=resolve(selection,view,fragments,citation=True)
            source=source_map[ref['source_id']]
            citation={k:deepcopy(source[k]) for k in ('source_id','report','context_id','locator')}
            citation.update({k:ref[k] for k in ('cell_id','start','end') if k in ref});citation['quote']=text
            binding=bind_citation(citation,source_map,view)
            locatable=binding['status']=='ok'
            citation_checks.append({'selection':selection,'path':item['path'],'citation':citation,'locatable':locatable,'binding':binding,'semantic_support':None})
            if not locatable:diagnostics.append(diagnostic(item['path'],'citation_binding_failed',binding=binding))
            identity=canonical(citation)
            if identity not in seen:citations.append(citation);seen.add(identity)
        except (ValueError,KeyError,TypeError) as exc:
            citation_checks.append({'selection':selection,'path':item['path'],'locatable':False,'error':str(exc),'semantic_support':None})
            diagnostics.append(diagnostic(item['path'],str(exc),submitted=selection))
    if not citation_checks:diagnostics.append(diagnostic('citations','report_citation_required'))
    # The new protocol derives duplicated execution metadata. If an older client
    # submits it anyway, validate it explicitly rather than silently correcting it.
    used=raw_answer.get('used_output_ids',rendered_ids if primary else None)
    selection_ok=isinstance(used,list) and all(isinstance(x,str) for x in used) and used==rendered_ids and len(used)==len(set(used))
    if not selection_ok:diagnostics.append(diagnostic('used_output_ids','executed_output_selection_mismatch',expected=rendered_ids,submitted=used))
    status_ok=raw_answer.get('check_status',status if primary else None)==status
    if not status_ok:diagnostics.append(diagnostic('check_status','executed_check_status_mismatch',expected=status,submitted=raw_answer.get('check_status')))
    valid=not diagnostics
    return {'valid':valid,'diagnostics':diagnostics,'protocol':protocol,
        'explanation':explanation if valid else None,'rendered_output_ids':rendered_ids,'numeric_provenance':provenance,
        'citations':citations,'citation_checks':citation_checks,'output_selection_valid':selection_ok,
        'check_status_valid':status_ok,'actual_check_status':status,'semantic_support':None,'explanation_fidelity':None}


def validate_submission(raw_answer,view,fragments,computation):
    """Deliver a legal prediction independently of the provenance audit.

    The exact previous checks remain available as legacy_strict_diagnostics.
    The normal explanation retains model prose with its status; the trusted
    view contains only located original text and successful executed outputs.
    Neither view certifies a financial interpretation or label correctness.
    """
    strict=validate_legacy_submission(raw_answer,view,fragments,computation)
    diagnostics=[]
    delivered=raw_answer.get('label') in ('entailed','refuted')
    if not delivered:diagnostics.append(diagnostic('label','final_schema'))
    primary='explanation_blocks' in raw_answer
    allowed={'label','explanation_blocks','citation_selections','used_output_ids','check_status'} if primary else {'label','explanation_parts','citation_selections','used_output_ids','check_status'}
    for key in raw_answer.keys()-allowed:diagnostics.append(diagnostic(key,'unexpected_final_field'))
    if primary:
        explanation,used,provenance,auto,errors=render_blocks(raw_answer.get('explanation_blocks'),view,fragments,computation,collect=True,context_citations=True)
    else:
        explanation,used,provenance,errors=render_explanation(raw_answer.get('explanation_parts'),view,fragments,computation,collect=True,context_citations=True)
        auto=[{'selection':p['ref'],'path':'explanation_parts.report_selection'} for p in provenance if p['kind']=='report']
        # Resolved context refs include a program-owned marker, not an input key.
        for item in auto:
            if item['selection'].get('context_only'):item['selection']={'source_id':item['selection']['source_id']}
    diagnostics.extend(errors)
    selections=raw_answer.get('citation_selections',[])
    if not isinstance(selections,list) or len(selections)>80:
        diagnostics.append(diagnostic('citation_selections','final_selection_schema'));selections=[]
    requested=auto+[{'selection':selection,'path':f'citation_selections[{i}]'} for i,selection in enumerate(selections)]
    source_map={x['source_id']:x for x in view['sources']};citations=[];checks=[];seen=set()
    for item in requested:
        selection=item['selection']
        try:
            ref,text=resolve_evidence(selection,view,fragments,citation=True,context=True)
            source=source_map[ref['source_id']]
            citation={k:deepcopy(source[k]) for k in ('source_id','report','context_id','locator')}
            citation.update({k:ref[k] for k in ('cell_id','start','end') if k in ref});citation['quote']=text
            if ref.get('context_only'):
                citation['context_only']=True
                binding={'purpose':'context_citation','original_request':{'selection':deepcopy(selection)},
                    'status':'ok','binding_mode':'exact_frozen_table_context','resolved_ref':ref,
                    'display_sha256':view['display_sha256'],'source_text_sha256':digest(source['text']),
                    'numeric_operand_eligible':False}
            else:binding=bind_citation(citation,source_map,view)
            locatable=binding['status']=='ok'
            checks.append({'selection':deepcopy(selection),'path':item['path'],'citation':citation,
                'locatable':locatable,'binding':binding,'semantic_support':None})
            if not locatable:
                diagnostics.append(diagnostic(item['path'],'citation_binding_failed',binding=binding));continue
            key=canonical(citation)
            if key not in seen:citations.append(citation);seen.add(key)
        except (ValueError,KeyError,TypeError) as exc:
            checks.append({'selection':deepcopy(selection),'path':item['path'],'locatable':False,'error':str(exc),'semantic_support':None})
            diagnostics.append(diagnostic(item['path'],str(exc),submitted=selection))
    if not citations:diagnostics.append(diagnostic('citations','report_citation_required'))
    status=[{'output_id':o['id'],'status':o['status'],'error':o.get('error')} for o in computation.get('outputs',[])]
    supplied_used=raw_answer.get('used_output_ids',used)
    selection_ok=isinstance(supplied_used,list) and all(isinstance(x,str) for x in supplied_used) and supplied_used==used and len(supplied_used)==len(set(supplied_used))
    if not selection_ok:diagnostics.append(diagnostic('used_output_ids','executed_output_selection_mismatch',expected=used,submitted=supplied_used))
    status_ok=raw_answer.get('check_status',status)==status
    if not status_ok:diagnostics.append(diagnostic('check_status','executed_check_status_mismatch',expected=status,submitted=raw_answer.get('check_status')))
    lexical=[d for d in diagnostics if d['code']=='unbound_explanation_number']
    material=[d for d in diagnostics if d['code']!='unbound_explanation_number']
    for d in diagnostics:
        d['severity']='warning'
        d['delivery_effect']='prediction_preserved' if delivered else 'prediction_rejected'
        d['layer']='numerical_prose' if d['code']=='unbound_explanation_number' else 'provenance_contract'
    trusted=[]
    for p in provenance:
        if p['kind']=='derived':trusted.append('Executed result '+json.dumps(p['output_id'],ensure_ascii=False)+': '+p['value']+'.')
        elif p['kind']=='report':trusted.append('Report'+(' table context' if p['ref'].get('context_only') else '')+': '+json.dumps(p['quote'],ensure_ascii=False)+'.')
        else:trusted.append('Statement asserts: '+json.dumps(p['quote'],ensure_ascii=False)+'.')
    trusted_text='\n'.join(trusted)+failed_disclosure(computation)
    # No model block is silently repaired into a certified product. Keep raw
    # input, display the audit status, and expose a separately named safe view.
    explanation=explanation or '[No usable explanation was submitted.]'
    if material:
        explanation+='\n[Unverified explanation references or contract fields: '+canonical([{'path':d['path'],'code':d['code']} for d in material])+'. The prediction is retained; this explanation has not passed provenance checks.]'
    if lexical:
        explanation+='\n[Numerical prose is model-written; exact report selections and successful executed outputs are separately recorded. Its financial meaning and arithmetic are not certified.]'
    provenance_errors=[d for d in material if d['code'] not in {'unexpected_final_field','executed_output_selection_mismatch','executed_check_status_mismatch'}]
    provenance_status=('partial' if provenance_errors else 'locatable') if citations else 'unverified'
    return {'valid':delivered,'prediction_delivered':delivered,'product_valid':delivered and not material,
        'legacy_strict_valid':strict['valid'],'legacy_strict_diagnostics':strict['diagnostics'],
        'provenance_status':provenance_status,'diagnostics':diagnostics,'protocol':strict['protocol'],
        'explanation':explanation if delivered else None,'trusted_explanation':trusted_text,
        'raw_explanation':deepcopy(raw_answer.get('explanation_blocks' if primary else 'explanation_parts')),
        'rendered_output_ids':used,'numeric_provenance':provenance,'citations':citations,
        'citation_checks':checks,'output_selection_valid':selection_ok,'check_status_valid':status_ok,
        'actual_check_status':status,'semantic_support':None,'explanation_fidelity':None}


def solve(task,pack,s,services,prompts,artifact_sink=None):
    def emit(event,payload):
        if artifact_sink is not None:artifact_sink(event,json.loads(canonical(payload)))
    def reject(diagnostics,phase):
        emit('validation',{'valid':False,'diagnostics':diagnostics,'phase':phase,'semantic_support':None,'explanation_fidelity':None})
        raise SubmissionContractError(diagnostics,phase)
    def parsed(raw,phase):
        try:return parse_object(raw)
        except (ValueError,TypeError,KeyError,RecursionError) as exc:
            reject([diagnostic(phase,str(exc))],phase)
    pack=json.loads(canonical(pack)); original=pack['freeze_sha256']
    if digest(canonical({k:v for k,v in pack.items() if k!='freeze_sha256'}))!=original or digest(pack['display'])!=pack['display_sha256']: raise ValueError('frozen_evidence_identity_mismatch')
    if json.loads(pack['display'])['sources']!=pack['sources']: raise ValueError('display_source_divergence')
    view={'statement':task.statement,'display_sha256':pack['display_sha256'],'sources':pack['sources']}
    fragments=catalog(view); payload=model_evidence(task.statement,pack)
    selector_text=selector_display(fragments)
    messages=[{'role':'system','content':prompts['system']},{'role':'user','content':prompts[f'S{s}']+'\n'+calculation_schema(s)+'\nOPERATOR_CONTRACTS\n'+canonical(operator_contracts())+'\n'+payload+'\nSELECTORS\n'+selector_text}]
    analysis_raw=services.llm('analysis',messages,4096,{'pack':pack})
    emit('analysis_raw',{'raw':analysis_raw,'messages_sha256':digest(canonical(messages))})
    analysis=parsed(analysis_raw,'analysis_parse');emit('analysis_parsed',{'analysis':analysis})
    analysis_errors=[];analysis_diagnostics=[]
    if not isinstance(analysis.get('analysis'),str) or not analysis['analysis'].strip() or 'calculation_plan' not in analysis:
        analysis_errors.append(diagnostic('analysis','analysis_schema'))
    if s==1:
        for key in ('source_correspondence','necessary_checks','conflicts','gaps'):
            if not isinstance(analysis.get(key),list):analysis_diagnostics.append(diagnostic('analysis.'+key,'S1_protocol_missing'))
    if analysis_errors:reject(analysis_errors,'analysis_schema')
    compiled,computation,errors=execute_plan(analysis['calculation_plan'],view,fragments)
    records=formal_records(computation)
    emit('computation',{'compiled_calculation_plan':compiled,'calculation_execution':computation,'plan_contract_errors':errors,'calculations':records})
    successful=[{'output_id':r['output_id'],'result':r['result']} for r in records]
    status=[{'output_id':o['id'],'status':o['status'],'error':o.get('error')} for o in computation.get('outputs',[])]
    submission=[{'role':'system','content':prompts['system']},{'role':'user','content':SUBMIT_PREFIX+SUBMIT_SCHEMA+'\n'+payload+'\nSELECTORS\n'+selector_text+'\nTENTATIVE_ANALYSIS\n'+canonical(analysis)+'\nSUCCESSFUL_OUTPUTS\n'+canonical(successful)+CHECK_STATUS_SUFFIX+canonical(status)}]
    final_raw=services.llm('submit',submission,2048,{'pack':pack,'computation':computation})
    emit('final_raw',{'raw':final_raw,'messages_sha256':digest(canonical(submission))})
    raw_answer=parsed(final_raw,'final_parse');emit('final_parsed',{'model_submission':raw_answer})
    validation=validate_submission(raw_answer,view,fragments,computation)
    s1_fields=('source_correspondence','necessary_checks','conflicts','gaps')
    checklist_present=all(key in analysis for key in s1_fields) if s else None
    checklist_type_valid=all(isinstance(analysis.get(key),list) for key in s1_fields) if s else None
    for d in analysis_diagnostics:
        d.update(severity='warning',delivery_effect='prediction_preserved' if validation['prediction_delivered'] else 'prediction_rejected',layer='analysis_protocol')
    validation['diagnostics'].extend(analysis_diagnostics)
    validation['legacy_strict_diagnostics'].extend(analysis_diagnostics)
    if analysis_diagnostics:
        validation['legacy_strict_valid']=False
        validation['product_valid']=False
        if validation['explanation'] is not None:
            validation['explanation']+='\n[S1 structured checks are missing or malformed; their completion is unverified.]'
    validation['analysis_diagnostics']=analysis_diagnostics
    validation['s1_checklist_present']=checklist_present
    validation['s1_checklist_type_valid']=checklist_type_valid
    validation['treatment_fidelity']={'condition':f'S{s}','analysis_protocol_valid':not analysis_diagnostics,
        's1_checklist_present':checklist_present,'s1_checklist_type_valid':checklist_type_valid,
        'required_checks_semantically_complete':None}
    emit('validation',validation)
    if not validation['valid']:raise SubmissionContractError(validation['diagnostics'])
    answer={'label':raw_answer['label'],'explanation':validation['explanation'],'citations':validation['citations'],'calculations':records}
    result={'answer':answer,'model_submission':raw_answer,'analysis':analysis,'compiled_calculation_plan':compiled,
        'plan_contract_errors':errors,'calculation_execution':computation,'citation_checks':validation['citation_checks'],
        'calculation_checks':[{'calculation':r,'matches_executed':True} for r in records],
        'output_selection_valid':validation['output_selection_valid'],'check_status_valid':validation['check_status_valid'],'actual_check_status':status,
        'used_output_ids':validation['rendered_output_ids'],'submission_protocol':validation['protocol'],'validation_diagnostics':validation['diagnostics'],
        'display_sha256':pack['display_sha256'],'freeze_sha256':original,'evidence_input_sha256':digest(payload),
        'selector_catalog_sha256':digest(selector_text),'messages_sha256':[digest(canonical(messages)),digest(canonical(submission))],
        'numeric_provenance':validation['numeric_provenance'],'explanation_rendering_valid':validation['product_valid'],
        'prediction_delivered':validation['prediction_delivered'],'product_valid':validation['product_valid'],
        'legacy_strict_valid':validation['legacy_strict_valid'],'legacy_strict_diagnostics':validation['legacy_strict_diagnostics'],
        'provenance_status':validation['provenance_status'],'raw_explanation':validation['raw_explanation'],
        'trusted_explanation':validation['trusted_explanation'],'explanation_warnings':validation['diagnostics'],
        'analysis_diagnostics':analysis_diagnostics,'s1_checklist_present':checklist_present,
        's1_checklist_type_valid':checklist_type_valid,'treatment_fidelity':validation['treatment_fidelity'],
        'semantic_support':None,'explanation_fidelity':None,'interface_version':9}
    emit('assembled',result)
    return result
