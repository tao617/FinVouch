"""030 explicit execution-scoped identities and physical observations only.

A transport can exist without an S gap. Only model-declared exact associations
create gap edges. Nothing here requests evidence, infers meaning or sets labels.
"""
from copy import deepcopy
import hashlib
import json
from .request_transport import _coverage, _new_physical, _reference_uses_new

ACTION_STATES = ('pending_calculation', 'missing_source',
                 'definition_or_attribution_unclear', 'located_conflict', 'no_action_available')
DIMENSIONS = ('entity', 'metric', 'period', 'unit_scope', 'relation')


def _namespace(value):
    if (not isinstance(value, dict) or set(value) != {'execution_id', 'task_id', 'R', 'S'}
            or any(not isinstance(value.get(k), str) or not value[k] or len(value[k]) > 256
                   for k in ('execution_id', 'task_id'))
            or any(type(value.get(k)) is not int or value[k] not in (0, 1) for k in ('R', 'S'))):
        raise ValueError('request030_execution_namespace_required')
    return deepcopy(value)


def _identity(prefix, namespace, **coordinates):
    key = {'version': 30, **_namespace(namespace), **coordinates}
    raw = json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return prefix + hashlib.sha256(raw).hexdigest()


def canonical_request_id(request_namespace, step, original_index):
    if type(step) is not int or step < 0 or type(original_index) is not int or original_index < 0:
        raise ValueError('request030_nonnegative_original_coordinates_required')
    return _identity('q030:', request_namespace, step=step, original_index=original_index)


def canonical_gap_id(request_namespace, step, dimension):
    if type(step) is not int or step < 0 or dimension not in DIMENSIONS:
        raise ValueError('gap030_original_coordinates_required')
    return _identity('g030:', request_namespace, step=step, dimension=dimension)


def _diagnose(state, code, *, step, dimension=None, **details):
    row = {'code': code, 'step': step, 'affects_binary_delivery': False, **details}
    if dimension is not None:
        row['dimension'] = dimension
    state.setdefault('identity_diagnostics', []).append(row)


def bind_request_flow(state, request_namespace, *, view=None):
    result = deepcopy(state) if isinstance(state, dict) else {}
    scope = _namespace(request_namespace)
    old = result.get('request_identity_namespace')
    if old is not None and old != scope:
        raise ValueError('request030_state_namespace_mismatch')
    result['request_identity_namespace'] = scope
    result['request_identity_verified'] = True
    for key in ('request_transport', 'request_flow', 'gaps', 'identity_diagnostics'):
        result.setdefault(key, [])
    if isinstance(view, dict):
        result['evidence_physical_coverage'] = _coverage(view.get('sources', []))
        result['evidence_source_ids'] = sorted({s['source_id'] for s in view.get('sources', [])})
    return result


def register_transport(state, requests, original_indices, *, step, namespace, request_decisions=(),
                       physical_request_ids=None):
    result = bind_request_flow(state, namespace)
    if len(requests) != len(original_indices):
        raise ValueError('request030_original_index_mapping')
    decisions = {d['original_index']: d for d in request_decisions if isinstance(d, dict)
                 and type(d.get('original_index')) is int}
    known = {t['request_id']: t for t in result['request_transport']}
    for request, index in zip(requests, original_indices):
        if not isinstance(request, dict) or request.get('kind') not in ('query', 'read'):
            continue
        decision = decisions.get(index, {})
        if decision.get('status') != 'admitted':
            continue
        identity = canonical_request_id(namespace, step, index)
        if identity in known:
            continue
        physical_id = (physical_request_ids or {}).get(index, identity)
        record = {'request_id': identity, 'transport_id': identity,
            'physical_request_id': physical_id, 'request_key': {**_namespace(namespace),
                'step': step, 'original_index': index},
            'step': step, 'original_request_index': index,
            'kind': request['kind'], 'target': deepcopy(request),
            'protocol_admission': 'admitted', 'protocol_reason': decision.get('reason'),
            'request_identity_verified': True, 'delivery': 'not_dispatched',
            'delivered_source_ids': [], 'new_delivered_source_ids': [],
            'delivered_selectors': [], 'new_physical_basis_by_source': {},
            'delivery_attribution_verified': False, 'physical_delivery_match': False,
            'basis_novelty_verified': False, 'semantic_interpretations_verified': False}
        result['request_transport'].append(record)
        known[identity] = record
    return result


def bind_gap_updates(state, raw_alignment, *, step, request_namespace, view=None):
    result = bind_request_flow(state, request_namespace)
    updates = result.get('history', [{}])[-1].get('updates', {}) if result.get('history') else {}
    raw_alignment = raw_alignment if isinstance(raw_alignment, dict) else {}
    transports = {t['request_id']: t for t in result['request_transport']}
    gaps = {g['gap_id']: g for g in result['gaps']}
    for field in DIMENSIONS:
        supplied = raw_alignment.get(field)
        if not isinstance(supplied, dict) or field not in updates:
            continue
        explicit = 'gap_id' in supplied or 'gap_ids' in supplied
        identities = supplied.get('gap_ids', [supplied['gap_id']] if 'gap_id' in supplied else [])
        if ('gap_ids' in supplied and 'gap_id' in supplied
                or not isinstance(identities, list) or len(identities) > 3 or explicit and not identities
                or any(not isinstance(i, str) for i in identities)):
            _diagnose(result, 'alignment030_invalid_gap_ids', step=step, dimension=field)
            continue
        selected = []
        if explicit:
            for identity in dict.fromkeys(identities):
                gap = gaps.get(identity)
                if gap is None or gap['dimension'] != field:
                    _diagnose(result, 'alignment030_unknown_or_wrong_dimension_gap', step=step,
                              dimension=field, gap_id=identity)
                else:
                    selected.append(gap)
        elif supplied.get('action_state') in ACTION_STATES:
            identity = canonical_gap_id(request_namespace, step, field)
            gap = gaps.get(identity)
            if gap is None:
                gap = {'gap_id': identity, 'dimension': field, 'origin_step': step,
                    'origin': {k: deepcopy(updates[field][k]) for k in
                               ('claim', 'evidence', 'evidence_version') if k in updates[field]},
                    'action_state': supplied['action_state'], 'origin_action_state': supplied['action_state'],
                    'status': updates[field]['status'],
                    'model_resolution': 'not_supplied', 'request_ids': [], 'history': [],
                    'pending': True, 'pending_scope': 'physical_basis_closure_not_semantic',
                    'basis_observation': {}, 'semantic_interpretations_verified': False}
                result['gaps'].append(gap)
                gaps[identity] = gap
            selected.append(gap)
        elif any(k in supplied for k in ('request_indices', 'request_ids')):
            _diagnose(result, 'alignment030_request_links_without_explicit_gap', step=step, dimension=field)
        if selected:
            canonical_gaps = [g['gap_id'] for g in selected]
            updates[field]['gap_ids'] = deepcopy(canonical_gaps)
            if len(canonical_gaps) == 1:
                updates[field]['gap_id'] = canonical_gaps[0]
            result['current'][field] = deepcopy(updates[field])
        linked = []
        indices = supplied.get('request_indices', [])
        if not isinstance(indices, list) or len(indices) > 3:
            _diagnose(result, 'alignment030_invalid_request_indices', step=step, dimension=field)
            indices = []
        for index in indices:
            rid = canonical_request_id(request_namespace, step, index) if type(index) is int and index >= 0 else None
            transport = transports.get(rid)
            if transport is None or transport['step'] != step:
                _diagnose(result, 'alignment030_unlinked_original_request_index', step=step,
                          dimension=field, original_request_index=index)
            elif rid not in linked:
                linked.append(rid)
        request_ids = supplied.get('request_ids', [])
        if (not isinstance(request_ids, list) or len(request_ids) > 3
                or any(not isinstance(i, str) for i in request_ids)):
            _diagnose(result, 'alignment030_invalid_request_ids', step=step, dimension=field)
            request_ids = []
        for rid in request_ids:
            if rid not in transports:
                _diagnose(result, 'alignment030_unknown_request_id', step=step, dimension=field, request_id=rid)
            elif rid not in linked:
                linked.append(rid)
        for gap in selected:
            # Sparse updates can name an old gap, but cannot guess an old request.
            gap['status'] = updates[field]['status']
            if supplied.get('action_state') in ACTION_STATES:
                gap['action_state'] = supplied['action_state']
            resolution = supplied.get('resolution')
            if resolution in ('pending', 'resolved', 'not_resolvable_from_current_evidence'):
                gap['model_resolution'] = resolution
            event = {'step': step, 'explicit_gap_reference': explicit, 'action_state': gap['action_state'],
                     'model_resolution': resolution, 'request_ids': deepcopy(linked)}
            gap['history'].append(event)
            for rid in linked:
                if rid not in gap['request_ids']:
                    gap['request_ids'].append(rid)
                if not any(f['gap_id'] == gap['gap_id'] and f['request_id'] == rid for f in result['request_flow']):
                    t = transports[rid]
                    result['request_flow'].append({'gap_id': gap['gap_id'], 'dimension': field,
                        'request_id': rid, 'step': t['step'],
                        'original_request_index': t['original_request_index'],
                        'model_reported_resolution': False, 'semantic_interpretations_verified': False})
            if gap['action_state'] == 'missing_source' and not linked and not gap['request_ids']:
                _diagnose(result, 'alignment030_missing_source_without_request_link', step=step,
                          dimension=field, gap_id=gap['gap_id'])
    # A legal ordinary R request is retained even if no S annotation links it.
    linked_ids = {f['request_id'] for f in result['request_flow']}
    for t in result['request_transport']:
        if t['step'] == step and t['request_id'] not in linked_ids:
            _diagnose(result, 'alignment030_transport_unlinked', step=step, request_id=t['request_id'])
    _sync_edges(result)
    return result


def observe_delivery(state, delivery, *, step, pack=None):
    result = deepcopy(state)
    sources = {s['source_id']: s for s in (pack or {}).get('sources', [])}
    present, before = set(sources), set(result.get('evidence_source_ids', []))
    snapshot_valid = (delivery.get('original_snapshot_sha256') == result.get('evidence_version', {}).get('snapshot_sha256')
                      and isinstance(delivery.get('original_snapshot_sha256'), str)
                      and delivery.get('updated_snapshot_sha256') == (pack or {}).get('freeze_sha256')
                      and isinstance((pack or {}).get('freeze_sha256'), str))
    for t in result.get('request_transport', []):
        if t['step'] != step:
            continue
        rid = t['physical_request_id']
        records = [d for d in delivery.get('request_validation', []) if d.get('request_id') == rid]
        valid = (len(records) == 1 and records[0].get('request_index') == t['original_request_index']
                 and records[0].get('status') == 'validated' and snapshot_valid)
        bundles = [b for b in (pack or {}).get('admitted_bundles', []) if b.get('request_id') == rid]
        ids, errors = set(), []
        for b in bundles:
            required = b.get('required_source_ids')
            if not isinstance(required, list) or not required or not set(required) <= present:
                errors.append('matching_bundle_source_not_delivered')
            else:
                ids.update(required)
        if not valid:
            errors.append('no_unique_admitted_physical_request_validation_or_snapshot')
        physical = bool(ids) and not errors
        candidates = ids & set(delivery.get('new_source_ids', [])) - before if physical else set()
        novel = {sid: _new_physical(sources[sid], result.get('evidence_physical_coverage')) for sid in candidates}
        novel = {sid: delta for sid, delta in novel.items() if delta['paragraph_spans'] or delta['table_rows']}
        record = records[0] if len(records) == 1 else {}
        t.update(delivered_source_ids=sorted(ids) if physical else [],
            delivered_selectors=[{'source_id': sid, 'context_id': sources[sid]['context_id'],
                                  'locator': deepcopy(sources[sid]['locator'])} for sid in sorted(ids)] if physical else [],
            new_delivered_source_ids=sorted(novel), new_physical_basis_by_source=novel,
            source_id_novel_but_physically_covered=sorted(candidates - set(novel)),
            delivery_attribution_verified=physical, physical_delivery_match=physical,
            basis_novelty_verified=bool(novel), attribution_errors=errors,
            delivery_reason=record.get('reason') or (None if physical else 'no_verified_delivery'),
            protocol_validation_status=record.get('status'),
            delivery='new_evidence_delivered' if novel else 'prior_evidence_reused' if physical else
                     'rejected' if record.get('status') == 'rejected' else 'no_verified_delivery')
    _sync_edges(result)
    return result


def _sync_edges(result):
    transports = {t['request_id']: t for t in result.get('request_transport', [])}
    for edge in result.get('request_flow', []):
        t = transports.get(edge['request_id'], {})
        for key in ('delivery', 'delivery_reason', 'delivered_source_ids', 'new_delivered_source_ids',
                    'new_physical_basis_by_source', 'delivery_attribution_verified'):
            if key in t:
                edge[key] = deepcopy(t[key])


def observe_not_executed(state, summary, *, step):
    result = deepcopy(state)
    for t in result.get('request_transport', []):
        if t['step'] == step:
            matches = [r for r in summary.get('requests', []) if r.get('request_id') == t['physical_request_id']]
            t.update(delivery='not_executed', delivery_reason=matches[0].get('reason') if len(matches) == 1
                     else 'no_acquisition_dispatched')
    _sync_edges(result)
    return result


def record_resolution_updates(state, *, step, view=None):
    result = deepcopy(state)
    updates = result.get('history', [{}])[-1].get('updates', {}) if result.get('history') else {}
    sources = {s['source_id']: s for s in (view or {}).get('sources', [])}
    transports = {t['request_id']: t for t in result.get('request_transport', [])}
    for gap in result.get('gaps', []):
        events = gap.get('history', [])
        if not events or events[-1]['step'] != step:
            continue
        event = events[-1]
        record = updates.get(gap['dimension'], {})
        refs = record.get('references', []) if record.get('physical_verified') is True else []
        new_basis, existing = [], []
        # Subsequent consumption requires BOTH explicit gap and request IDs.
        for rid in event['request_ids'] if event['explicit_gap_reference'] else []:
            t = transports.get(rid, {})
            for ref in refs:
                sid = ref.get('source_id')
                if sid in t.get('new_delivered_source_ids', []) and _reference_uses_new(
                        ref, sources.get(sid), t.get('new_physical_basis_by_source', {}).get(sid)):
                    new_basis.append({'request_id': rid, 'reference': deepcopy(ref), 'delivery_step': t['step']})
        new_refs = [r['reference'] for r in new_basis]
        existing = [deepcopy(r) for r in refs if r not in new_refs and r.get('source_id') != 'claim']
        calculations = []
        if event['explicit_gap_reference']:
            for calc in record.get('calculations', []):
                origins = [h['step'] for h in result.get('calculation_history', [])
                    for o in h.get('outputs', []) if o.get('actual_output_id') == calc['id']
                    and o.get('status') == 'ok' and type(o.get('value')) is type(calc.get('value'))
                    and o.get('value') == calc.get('value')]
                if len(origins) != 1:
                    _diagnose(result, 'alignment030_unobserved_actual_calculation_origin', step=step,
                              dimension=gap['dimension'], gap_id=gap['gap_id'], output_id=calc.get('id'))
                    continue
                origin = origins[0]
                calculations.append({**deepcopy(calc), 'origin_step': origin,
                    'retained_from_prior_step': origin < step})
        observation = {'step': step, 'new_range': new_basis,
            'existing_range': existing if event['explicit_gap_reference'] else [],
            'actual_calc': calculations, 'semantic_interpretations_verified': False}
        event['basis_observation'] = deepcopy(observation)
        # An empty sparse update is a real empty event, not erasure of the
        # last observed basis or an implicit model retraction/reopening.
        if new_basis or observation['existing_range'] or calculations:
            gap['basis_observation'] = {**observation, 'retained_from_prior_step': False}
        elif gap.get('basis_observation'):
            gap['basis_observation']['retained_from_prior_step'] = gap['basis_observation'].get('step') != step
        physical = bool(new_basis) if gap.get('origin_action_state', gap['action_state']) == 'missing_source' else bool(new_basis or existing or calculations)
        resolution = event['model_resolution']
        if resolution in ('pending', 'not_resolvable_from_current_evidence'):
            gap['pending'] = True
        elif resolution == 'resolved' and event['explicit_gap_reference'] and physical:
            gap['pending'] = False
        for edge in result.get('request_flow', []):
            if edge['gap_id'] != gap['gap_id']:
                continue
            basis = [b for b in new_basis if b['request_id'] == edge['request_id']]
            current = {'step': step, 'model_reported_resolution':
                       resolution == 'resolved' if resolution is not None else None,
                       'new_delivered_basis_referenced': bool(basis),
                       'physical_resolution_basis_verified': bool(basis and resolution == 'resolved'),
                       'semantic_interpretations_verified': False}
            edge.setdefault('resolution_history', []).append(current)
            if resolution is not None:
                edge['model_reported_resolution'] = resolution == 'resolved'
                edge['resolution_step'] = step
                if resolution != 'resolved':
                    edge['physical_resolution_basis_verified'] = False
            if basis:
                edge['new_delivered_basis_referenced'] = True
                edge['physical_resolution_basis_verified'] = resolution == 'resolved'
                edge['basis_observation_step'] = step
            edge['basis_retained_from_prior_step'] = (
                edge.get('basis_observation_step') is not None and edge['basis_observation_step'] != step)
    return result


def feedback_flow(state):
    result = []
    for t in state.get('request_transport', []) if isinstance(state, dict) else []:
        edges = [f for f in state.get('request_flow', []) if f['request_id'] == t['request_id']]
        result.append({**{k: deepcopy(t[k]) for k in ('request_id', 'step', 'original_request_index',
            'delivery', 'delivery_reason', 'new_delivered_source_ids') if k in t},
            'dimensions': list(dict.fromkeys(f['dimension'] for f in edges)),
            'gap_ids': list(dict.fromkeys(f['gap_id'] for f in edges)), 'linked': bool(edges),
            'new_delivered_source_count': len(t.get('new_delivered_source_ids', []))})
    return sorted(result, key=lambda row: (-row['step'], row['original_request_index']))


def feedback_gaps(state):
    return deepcopy(sorted(state.get('gaps', []) if isinstance(state, dict) else [],
                           key=lambda g: (not g['pending'], g['origin_step'], g['dimension'])))


def feedback_diagnostics(state):
    return deepcopy(state.get('identity_diagnostics', []) if isinstance(state, dict) else [])
