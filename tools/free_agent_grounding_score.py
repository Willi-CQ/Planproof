"""Closed CPU-only paired scoring; never mount this worker on inference GPUs."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from tools import free_agent_environment as env
from tools import free_agent_external as data
from tools import free_agent_grounding as g
from tools import free_agent_real_data as corpus
from tools import free_agent_train as training
from tools.free_agent_external_remote import mounted
from tools.free_agent_grounding_inference import verify_prepared
from tools.free_agent_grounding_remote import GATE, read, select_packet, unpack


def matched_objects(proposals, expected):
    remaining = list(proposals)
    matches = 0
    for obj in expected:
        choices = [(training.bbox_iou(obj['bbox'], p['bbox']), i) for i, p in enumerate(remaining)
                   if p['category'] == obj['category']]
        if choices and max(choices)[0] >= .5:
            remaining.pop(max(choices)[1])
            matches += 1
    return {'matched': matches, 'proposed': len(proposals), 'expected': len(expected)}


def evaluate(row, prediction, annotation):
    task, expected = row['task'], row['target']
    result = {'success': False, 'status': prediction.get('status', 'missing'), 'task': task,
              'source': row['provenance']['dataset'], 'language': row['language']}
    if task == 'classify':
        answer = prediction.get('answer', {})
        try:
            result['success'] = (prediction.get('status') == 'candidate' and answer['kind'] == 'classify'
                                 and g.category(answer['category']) == expected['category']
                                 and g.category(answer['value']) == expected['category'])
        except (KeyError, ValueError, TypeError):
            pass
        result['metric'] = 'classification_label_only; supplied_query_bbox_not_localization'
    else:
        wanted = expected['category']
        gold = [{'category': o['category'], 'bbox': o['bbox']} for o in annotation['objects'] if o['category'] == wanted]
        if row['query_region'] is not None:
            a, b, c, d = row['query_region']
            gold = [o for o in gold if a <= (o['bbox'][0]+o['bbox'][2])/2 <= c and b <= (o['bbox'][1]+o['bbox'][3])/2 <= d]
        inventory = prediction.get('inventory', {})
        objects = inventory.get('objects', [])
        result.update(matched_objects(objects, gold))
        if task == 'count':
            result.update(polarity='positive' if expected['value'] else 'zero',
                          expected_value=expected['value'], returned_value=inventory.get('value'),
                          wrong_numeric=prediction.get('status') == 'candidate' and inventory.get('value') != expected['value'])
            result['success'] = prediction.get('status') == 'candidate' and inventory.get('value') == expected['value']
        else:
            result['success'] = (prediction.get('status') == 'candidate' and result['matched'] == result['expected']
                                 and result['proposed'] == result['expected'])
    return result


def summarize(cases):
    result = {'cases': len(cases), 'success': sum(c['success'] for c in cases),
              'statuses': dict(Counter(c['status'] for c in cases))}
    classification = [c for c in cases if c['task'] == 'classify']
    result['classification'] = {'correct': sum(c['success'] for c in classification), 'total': len(classification)}
    for source in data.SOURCES:
        items = [c for c in classification if c['source'] == source]
        result['classification'][source] = {'correct': sum(c['success'] for c in items), 'total': len(items)}
    for key in ('matched', 'expected', 'proposed'):
        result[key] = sum(c.get(key, 0) for c in cases)
    result['precision'] = result['matched']/max(1, result['proposed'])
    result['recall'] = result['matched']/max(1, result['expected'])
    for polarity in ('positive', 'zero'):
        items = [c for c in cases if c.get('polarity') == polarity]
        result['count_'+polarity] = {'correct': sum(c['success'] for c in items), 'total': len(items),
                                     'wrong_numeric': sum(c['wrong_numeric'] for c in items)}
    return result


def progress_gate(full, crop, pairs):
    checks = {'classification_net_gain': crop['classification']['correct'] - full['classification']['correct'] >= GATE['minimum_classification_net_gain'],
              'free_grounding_tp_gain': crop['matched'] - full['matched'] >= GATE['minimum_free_grounding_tp_gain'],
              'precision_not_worse': crop['precision'] >= full['precision'],
              'recall_not_worse': crop['recall'] >= full['recall'],
              'cad_classification_not_worse': crop['classification']['FloorPlanCAD']['correct'] >= full['classification']['FloorPlanCAD']['correct'],
              'all_cases_answered': all(c[arm]['status'] == 'candidate' for c in pairs for arm in ('full', 'crop')),
              'no_new_wrong_numeric': not any(c['crop'].get('wrong_numeric') and not c['full'].get('wrong_numeric') for c in pairs),
              'positive_count_not_worse': crop['count_positive']['correct'] >= full['count_positive']['correct'],
              'zero_count_not_worse': crop['count_zero']['correct'] >= full['count_zero']['correct']}
    return {'passed': all(checks.values()), 'checks': checks, 'frozen_policy': GATE,
            'tiny_development_packet_not_significance_or_qualification': True}


def score(out):
    env.remote_guard()
    root, _ = verify_prepared()
    if read(root / 'progress-gate.json') != GATE:
        raise ValueError('Predeclared progress gate changed')
    predictions_root = mounted('grounding-v2-comparison')
    closed = read(predictions_root / 'receipt.json')
    if closed['status'] != 'closed' or env.digest(predictions_root / 'predictions.jsonl') != closed['predictions_sha256']:
        raise ValueError('Prediction stream is not closed and bound')
    validation = unpack('validation')
    rows = list(data.read_rows(validation / 'qa/validation.jsonl'))
    groups = read(root / 'source-groups.json')
    selected = select_packet(rows, groups['excluded_old'], 'A')
    packet = read(root / 'packet-A/inputs.json')
    predictions = list(data.read_rows(predictions_root / 'predictions.jsonl'))
    prefixes = read(mounted('grounding-v2-admission/prefixes.json'))
    if [r['id'] for r in selected] != [r['id'] for r in packet['inputs']] or [r['id'] for r in selected] != [r['id'] for r in predictions]:
        raise ValueError('Frozen selection/order/denominator differs')
    pairs, routing = [], []
    for row, public, prediction in zip(selected, packet['inputs'], predictions):
        # Independently reject any closed candidate whose actual recorded native
        # inputs, executed crops, raw JSON or assembled answer changed.
        router = prediction['router']
        if router['status'] == 'answered':
            if router['prefix_signature'] != prefixes['router'][row['id']]:
                raise ValueError('Closed router prefix differs')
            if prediction['compiled'] != g.compile_program(router['output'], public['context']):
                raise ValueError('Compiled result differs from the unchanged model proposal')
        for arm in ('full', 'crop'):
            candidate = prediction['arms'][arm]
            if candidate['status'] != 'candidate':
                continue
            if len(candidate['views']) != len(public['arms'][arm]) or candidate['seconds'] > 45:
                raise ValueError('Candidate lost a required view or exceeded its case envelope')
            for response, declared in zip(candidate['views'], public['arms'][arm]):
                if (response['view'] != declared['view'] or response['status'] != 'answered'
                        or response['prefix_signature'] != prefixes['vision'][declared['view']['view_id']]
                        or response['parsed'] != training.finite_json(response['output'])):
                    raise ValueError('Closed raw/view/source/prefix binding differs')
            if row['task'] == 'classify':
                actual = candidate['views'][0]
                if candidate['answer'] != g.source_answer(actual['parsed'], public['context'], actual['view'])[0]:
                    raise ValueError('Class answer changed after the raw model proposal')
            elif candidate['inventory'] != g.merge_inventory(candidate['views'], category_name=g.parse_request(public['context'])['category']):
                raise ValueError('Source-bound inventory differs from executed view proposals')
        annotation = read(env.safe_file(validation, row['provenance']['annotation_path']))
        expected_hash = annotation.get('source_png_sha256', row['provenance']['source_image_sha256'])
        if public['context']['source_image_sha256'] != expected_hash:
            raise ValueError('Inference source differs from annotation source')
        pair = {'id': row['id'], 'task': row['task'], 'source': row['provenance']['dataset'], 'language': row['language']}
        for arm in ('full', 'crop'):
            pair[arm] = evaluate(row, prediction['arms'][arm], annotation)
        pairs.append(pair)
        expected_router = corpus.router_target(row)
        raw = prediction['router']
        raw_metrics = data.case_metrics(raw, expected_router, 'router', corpus.contract())
        compiled = prediction.get('compiled', {})
        routing.append({'id': row['id'], 'raw': raw_metrics,
                        'compiled_program_matches_teacher': compiled.get('program') == expected_router,
                        'compiled_status': compiled.get('status', 'missing'),
                        'algorithm_execution_claimed': False})
    summaries = {arm: summarize([p[arm] for p in pairs]) for arm in ('full', 'crop')}
    result = {'protocol': g.PROTOCOL, 'status': 'closed_paired_research_comparison', 'cases': pairs,
              'summaries': summaries, 'routing': routing, 'progress_gate': progress_gate(summaries['full'], summaries['crop'], pairs),
              'predictions_receipt_sha256': env.digest(predictions_root / 'receipt.json'),
              'paid_spend_eur': 0, 'human_reviewed': False, 'qualified': False, 'internal_test_used': False}
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    env.dump(out / 'scores.json', result)
    print(json.dumps({'summaries': summaries, 'progress_gate': result['progress_gate']}), flush=True)
    return result
