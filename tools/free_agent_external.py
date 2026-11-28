"""Explicit external-data pilot recipe; the owned-data admission stays unchanged.

Pure selection/scoring helpers are fixture-tested remotely. Reading/preparing the
real corpus, model token admission and training are private-worker operations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path, PurePosixPath
import tarfile

from tools import free_agent_environment as env

PROTOCOL = 'planproof-external-pilot-v1'
DATA_PROTOCOL = 'planproof-external-floorplan-qa-v1'
CORPUS_MANIFEST = 'b5fe06f29b6b2c91c7f1dc0ab968d7fa4fd71e72664b5d252878414a6663c49d'
PACKAGE_RECEIPT = '3cb44ab6924bee133d3654932f6141e2c0ba3ddf5d0386d3176fdd20dd123fcc'
INDEPENDENT_RECEIPT = 'ff5912ff0643c2e2010871ad4c8974768227cd49257e780e7b3936b1d459e872'
SOURCES = ('FloorPlanCAD', 'ResPlan')
TASKS = ('router', 'vision')
TRAIN_SIZE = {'router': 512, 'vision': 256}
PROBE_SIZE = 32
HARD_JOB_SECONDS = 2400
DEVICE_SECONDS_PER_JOB = 4800


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read_rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(canonical(row) + '\n')


def stratum(row):
    source = row['provenance']['dataset']
    if source not in SOURCES or row['language'] not in ('en', 'de'):
        raise ValueError('Only the admitted external source/language families are allowed')
    return source, row['task'], row['language']


def select_balanced(rows, count, split):
    """Fixed source halves and coverage-first task/language round robin.

    Ranking uses public identities only, never targets, answer correctness, model
    outputs or loss. Bounded per-stratum reservoirs avoid retaining the full corpus.
    """
    if type(count) is not int or count < 2 or count % 2 or split not in ('train', 'validation'):
        raise ValueError('Even positive count and explicit train/validation split required')
    quota = count // 2
    heaps = defaultdict(list)
    for row in rows:
        if row.get('split') != split or row.get('label_status') != 'derived_publisher_annotation':
            raise ValueError('Wrong split or supervision origin')
        if row['provenance'].get('stoa_material_used') is not False:
            raise ValueError('Stoa may not enter this pilot')
        key = stratum(row)
        rank = int(identity({'seed': 49, 'id': row['id'], 'split': split}), 16)
        entry = (-rank, row['id'], row)
        if len(heaps[key]) < quota:
            heapq.heappush(heaps[key], entry)
        elif entry[:2] > heaps[key][0][:2]:
            heapq.heapreplace(heaps[key], entry)
    candidates = {key: [x[2] for x in sorted(values, key=lambda x: (-x[0], x[1]))]
                  for key, values in heaps.items()}
    selected, source_ids, prompt_hashes = [], set(), set()
    per_plan = Counter()
    distribution = Counter()
    for source in SOURCES:
        cells = sorted(key for key in candidates if key[0] == source)
        if not cells or len(cells) > quota:
            raise ValueError('Requested sample cannot cover all source/task/language cells')
        # Deduplicated text-only router templates can retain EN/DE abstention
        # questions from the SAME original plan. Their scarce cells go first;
        # allow at most four distinct router questions per plan, versus one for
        # vision, rather than silently omitting a language/task or duplicating
        # prompts. The final distinct-plan count is reported explicitly.
        coverage_order = sorted(cells, key=lambda key: (len(candidates[key]), key))
        positions = dict.fromkeys(cells, 0)
        retained = 0
        while retained < quota:
            progress = False
            for key in coverage_order:
                while positions[key] < len(candidates[key]):
                    row = candidates[key][positions[key]]
                    positions[key] += 1
                    public_hash = identity(row['prompt'] if 'prompt' in row else
                                           {'messages': row['messages'][:-1], 'images': row['images']})
                    plan_cap = 4 if 'prompt' in row else 1
                    if per_plan[row['source_id']] >= plan_cap or public_hash in prompt_hashes:
                        continue
                    selected.append(row)
                    source_ids.add(row['source_id'])
                    per_plan[row['source_id']] += 1
                    prompt_hashes.add(public_hash)
                    distribution['/'.join(key)] += 1
                    retained += 1
                    progress = True
                    break
                if retained == quota:
                    break
            if not progress:
                raise ValueError('Insufficient distinct source plans/public prompts for the declared sample')
        if any(distribution['/'.join(key)] == 0 for key in cells):
            missing = [key for key in cells if distribution['/'.join(key)] == 0]
            raise ValueError(f'Supported source/task/language cells omitted: {missing}; split={split}')
    if len(source_ids) < count // 2:
        raise ValueError('Sample contains too few distinct source plans')
    selected.sort(key=lambda row: identity({'order_seed': 49, 'id': row['id']}))
    return selected, {'count': len(selected), 'source_halves': dict(Counter(stratum(r)[0] for r in selected)),
                      'strata': dict(distribution), 'unique_source_plans': len(source_ids),
                      'maximum_questions_per_plan': max(per_plan.values()),
                      'selection_uses_answers_or_model_outputs': False, 'split': split}


def public_input(row, task):
    """An allowlist projection, never removal of a few guessed gold fields."""
    if task not in TASKS or row['split'] != 'validation':
        raise ValueError('Only validation public inputs may enter the pilot probe')
    result = {key: row[key] for key in ('id', 'group_id', 'source_id', 'split', 'language', 'task')}
    result['dataset'] = row['provenance']['dataset']
    if task == 'router':
        result['prompt'] = row['prompt']
    else:
        result.update(messages=row['messages'][:-1], images=row['images'])
    messages = result['prompt'] if task == 'router' else result['messages']
    if not messages or any(m['role'] not in ('system', 'user') for m in messages):
        raise ValueError('Evaluation inputs must not contain assistant answers')
    return result


def unpack_verified(path, package, split, out):
    """One streaming pass; verify every physical member against its shard manifest."""
    if split not in ('train', 'validation'):
        raise ValueError('Internal test is not admitted to this pilot')
    if env.digest(path) != package['sha256'] or Path(path).stat().st_size != package['bytes']:
        raise ValueError('Frozen package bytes differ')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seen, total = {}, 0
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = member.name
            parts = PurePosixPath(name)
            allowed = name in ('manifest.json', 'contracts.json', f'qa/{split}.jsonl',
                               f'vision/{split}.jsonl', f'router/{split}.jsonl')
            allowed |= name.startswith(('licenses/', f'images/{split}/', f'source_annotations/{split}/'))
            if (not member.isfile() or name in seen or not allowed or parts.is_absolute()
                    or '..' in parts.parts or '\\' in name or ':' in name):
                raise ValueError('Unsafe, repeated or other-split member')
            total += member.size
            if member.size > 9 * 1024**3 or total > 18 * 1024**3:
                raise ValueError('Corpus extraction exceeds its bounded byte allowance')
            target = out / name
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with archive.extractfile(member) as source, target.open('xb') as dest:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    dest.write(block)
                    h.update(block)
            seen[name] = h.hexdigest()
    if seen.pop('manifest.json', None) != package['manifest_sha256']:
        raise ValueError('Frozen shard manifest differs')
    manifest = json.loads((out / 'manifest.json').read_text())
    if (manifest['schema'] != DATA_PROTOCOL or manifest['shard_split'] != split
            or manifest['other_split_images_or_answers_included'] is not False
            or manifest['files'] != seen or len(seen) + 1 != package['files']):
        raise ValueError('Physical members differ from declared split/files')
    return {'split': split, 'members': len(seen) + 1, 'sha256': package['sha256'],
            'uncompressed_bytes': total, 'all_member_hashes_verified': True}


def validate_selected(row, task, root, manifest):
    from jsonschema import Draft202012Validator
    from tools.free_agent_data import TARGET_SCHEMA
    from tools.free_agent_real_data import ANSWER_SCHEMA, contract, public_router_prompt, public_vision_prompt
    root = Path(root)
    if row['provenance']['dataset'] not in SOURCES or row['provenance']['stoa_material_used'] is not False:
        raise ValueError('Unexpected corpus source')
    Draft202012Validator(TARGET_SCHEMA if task == 'router' else ANSWER_SCHEMA).validate(row['target'])
    if task == 'router':
        if row['prompt'] != public_router_prompt(
                _canonical_question(root, row)['question'], row['provenance'],
                _canonical_question(root, row)['query_region'], contract()):
            raise ValueError('Router input differs from the admitted public contract')
        if row['completion'] != [{'role': 'assistant', 'content': canonical(row['target'])}]:
            raise ValueError('Router target bytes differ')
    else:
        if row['messages'][:-1] != public_vision_prompt(
                _canonical_question(root, row)['question'], row['provenance'], ANSWER_SCHEMA):
            raise ValueError('Vision input differs from the admitted public contract')
        if row['messages'][-1] != {'role': 'assistant', 'content': canonical(row['target'])}:
            raise ValueError('Vision target bytes differ')
        for relative in row['images']:
            if env.digest(env.safe_file(root, relative)) != manifest['files'].get(relative):
                raise ValueError('Selected source image differs')


_QUESTION_CACHE = {}


def _canonical_question(root, row):
    # Cache only selected lookup results; remote preparation primes this in one pass.
    key = str(Path(root)), row['id']
    if key not in _QUESTION_CACHE:
        raise ValueError('Selected canonical question has not been independently bound')
    return _QUESTION_CACHE[key]


def bind_selected_questions(root, rows):
    root = Path(root)
    wanted = {r['id'] for r in rows}
    split = rows[0]['split']
    for question in read_rows(root / 'qa' / f'{split}.jsonl'):
        if question['id'] in wanted:
            _QUESTION_CACHE[str(root), question['id']] = question
    if any((str(root), key) not in _QUESTION_CACHE for key in wanted):
        raise ValueError('Selected question missing from bound canonical stream')


def verify_allocation(registry, task, now):
    from datetime import datetime, timezone
    observed = datetime.fromisoformat(registry['quota_observed_at'].replace('Z', '+00:00'))
    age = (now - observed.astimezone(timezone.utc)).total_seconds()
    entries = registry['open_reservations']
    if (registry.get('schema') != 'planproof-external-pilot-allocation-v1'
            or registry.get('paid_spend_eur') != 0 or registry.get('development_device_seconds_max') != 43200
            or registry.get('reserved_final_device_seconds') != 7200 or not 0 <= age <= 3600
            or registry.get('closed_actual_device_seconds', 0) < 30744
            or {e.get('task') for e in entries} != set(TASKS) or len(entries) != 2
            or any(e.get('reserved_device_seconds') != DEVICE_SECONDS_PER_JOB for e in entries)
            or registry['closed_actual_device_seconds'] + sum(e['reserved_device_seconds'] for e in entries) > 43200
            or registry.get('provider_remaining_hours', 0) * 3600 < 7200 + sum(e['reserved_device_seconds'] for e in entries)
            or task not in TASKS):
        raise ValueError('Fresh free quota and both bounded development allocations are required')
    return next(e for e in entries if e['task'] == task)


def case_metrics(record, expected, task, contract):
    from jsonschema import Draft202012Validator, ValidationError
    from tools.free_agent_train import finite_json, bbox_iou
    result = {'strict_json': False, 'schema_valid': False, 'exact_target': False}
    kind = 'router' if task == 'router' else expected['kind']
    if kind == 'count':
        result['count_exact'] = False
    if kind in ('classify', 'read_text', 'compare', 'spatial', 'abstain'):
        result['value_exact'] = False
    if kind in ('locate', 'classify'):
        result.update(matched_objects=0, expected_objects=len(expected['objects']), proposed_objects=0)
    if record['status'] != 'answered':
        return result
    try:
        parsed = finite_json(record['output'])
        result['strict_json'] = True
        schema = contract['router_target_schema'] if task == 'router' else contract['vision_target_schema']
        Draft202012Validator(schema).validate(parsed)
        if task == 'router':
            for step in parsed['steps']:
                Draft202012Validator(contract['tools'][step['tool']]['parameters']).validate(step['arguments'])
    except (ValueError, TypeError, KeyError, ValidationError):
        return result
    result.update(schema_valid=True, exact_target=parsed == expected)
    if task == 'router':
        result.update(operation=parsed['operation'] == expected['operation'],
                      tool_sequence=parsed['steps'] == expected['steps'])
        return result
    same = parsed['kind'] == expected['kind'] and parsed['category'] == expected['category']
    if kind == 'count':
        result['count_exact'] = same and parsed['value'] == expected['value']
    if 'value_exact' in result:
        result['value_exact'] = same and parsed['value'] == expected['value']
    if 'matched_objects' in result:
        remaining = list(parsed['objects']) if same else []
        result['proposed_objects'] = len(parsed['objects'])
        for obj in expected['objects']:
            options = [(bbox_iou(obj['bbox'], other['bbox']), i) for i, other in enumerate(remaining)
                       if obj['category'] == other['category']]
            if options and max(options)[0] >= 0.5:
                remaining.pop(max(options)[1])
                result['matched_objects'] += 1
    return result
