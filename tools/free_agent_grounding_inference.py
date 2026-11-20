"""Real CPU processor admission and bounded fixed-weight paired crop inference."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import time

from tools import free_agent_environment as env
from tools import free_agent_external as data
from tools import free_agent_grounding as g
from tools import free_agent_train as training
from tools.free_agent_adapter_evaluate_remote import load_model, native_generation_tokens
from tools.free_agent_external_remote import mask_admission, mounted, processor_for
from tools.free_agent_grounding_remote import read
from tools.free_agent_real_data_audit import CAD_RASTER_POLICY


def verify_prepared():
    root = mounted('grounding-v2-prepared')
    receipt = read(root / 'receipt.json')
    if (receipt['protocol'] != g.PROTOCOL or receipt['status'] != 'prepared_cpu_only'
            or receipt['heldout_gold_included'] is not False or receipt['internal_test_used'] is not False
            or receipt['bank']['registration_plans'] != 30 or receipt['bank']['maximum_roundtrip_error'] > 1e-6):
        raise ValueError('Prepared source/crop gates missing')
    for name, expected in receipt['files'].items():
        if env.digest(env.safe_file(root, name)) != expected:
            raise ValueError('Prepared file hash changed')
    groups = read(root / 'source-groups.json')
    if any(set(groups[a]) & set(groups[b]) for a, b in (('A', 'B'), ('training', 'A'), ('training', 'B'), ('excluded_old', 'A'), ('excluded_old', 'B'))):
        raise ValueError('Training/old development/source group overlap')
    for phase, count in (('A', 16), ('B', 8)):
        packet = read(root / f'packet-{phase}/inputs.json')
        if packet['heldout_gold_included'] is not False or len(packet['inputs']) != count:
            raise ValueError('Public inference packet changed')
        for row in packet['inputs']:
            if set(row) != {'id', 'group_id', 'source_id', 'split', 'task', 'language', 'dataset', 'context', 'router_prompt', 'arms', 'source'}:
                raise ValueError('Unexpected heldout input fields')
            g.parse_request(row['context'])
    return root, receipt


def verify_adapters(expected):
    verified = {}
    for task in data.TASKS:
        root = mounted(f'external-{task}-results')
        receipt = read(root / 'receipt.json')
        pin = expected[task]
        if env.digest(root / 'receipt.json') != pin['receipt_sha256']:
            raise ValueError('Original trained-adapter receipt differs from frozen registry')
        if (receipt['status'] != 'trained_exported_predictions_closed' or not receipt['adapter_weights_changed']
                or not receipt['save_reload_parity'] or not receipt['optimizer_state_resume_exercised']):
            raise ValueError('Existing adapter is not a proven changed/resumed export')
        for name, digest in pin['files'].items():
            if env.digest(env.safe_file(root / 'adapter', name)) != digest:
                raise ValueError('Original adapter bytes changed')
        actual = {p.name for p in (root / 'adapter').iterdir() if p.is_file()}
        if actual != set(pin['files']):
            raise ValueError('Undeclared adapter files')
        verified[task] = {'receipt_sha256': pin['receipt_sha256'], 'files': pin['files'],
                          'optimizer_steps': receipt['global_step']}
    return verified


def processor_batch(processor, task, turns, image=None):
    if task == 'vision':
        from trl.data_utils import prepare_multimodal_messages
        turns = prepare_multimodal_messages(turns, images=[image])
    return processor.apply_chat_template(turns, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, return_dict=True, return_tensors='pt')


def batch_signature(batch):
    # This binds token IDs AND actual postprocessor image tensors, not file names.
    hashes = {}
    for key, value in batch.items():
        array = value.detach().cpu().contiguous().numpy()
        hashes[key] = {'shape': list(array.shape), 'dtype': str(array.dtype),
                       'sha256': hashlib.sha256(array.tobytes()).hexdigest()}
    return {'tensors': hashes, 'input_tokens': int(batch['input_ids'].shape[-1])}


def independent_bank_audit(root):
    """Recompute labels and actual crop pixels without the crop/mapping helpers."""
    from PIL import Image
    from tools.free_agent_grounding_remote import extract_originals, unpack
    train = unpack('train')
    records = list(data.read_rows(root / 'bank/all.jsonl'))
    wanted = {r['source_id'] for r in records}
    sources = {}
    for row in data.read_rows(train / 'qa/train.jsonl'):
        if row['source_id'] in wanted:
            sources.setdefault(row['source_id'], row)
    originals = extract_originals(wanted)
    checked, annotations = set(), {}
    for row in records:
        source = sources[row['source_id']]
        annotation = annotations.setdefault(row['source_id'], read(env.safe_file(train, source['provenance']['annotation_path'])))
        view = row['view']
        source_path = (originals / (row['source_id'].split(':')[1]+'.png') if row['dataset'] == 'FloorPlanCAD'
                       else env.safe_file(train, source['images'][0]))
        expected_hash = annotation.get('source_png_sha256', source['provenance']['source_image_sha256'])
        if view['source_image_sha256'] != expected_hash:
            raise ValueError('Training crop source hash differs from original annotation source')
        if row['images'][0] not in checked:
            if env.digest(source_path) != expected_hash or env.digest(root / row['images'][0]) != view['raster_sha256']:
                raise ValueError('Training source/crop bytes changed')
            with Image.open(source_path) as original, Image.open(root / row['images'][0]) as crop:
                region = original.crop(view['pixel_bbox'])
                policy = view.get('raster_policy')
                if policy == CAD_RASTER_POLICY:
                    # Independent oracle for newly prepared crops, including PNG color keys.
                    rgba = region.convert('RGBA')
                    white = Image.new('RGBA', rgba.size, 'white')
                    pixels = Image.alpha_composite(white, rgba).convert('RGB')
                elif policy is None:
                    # Historical archives identified by their receipts used discarded alpha.
                    pixels = region.convert('RGB')
                else:
                    raise ValueError('Unknown training crop raster policy')
                if pixels.size != crop.size or pixels.tobytes() != crop.convert('RGB').tobytes():
                    raise ValueError('Training crop pixels differ from independently sliced original')
                w, h = original.size
                if list(original.size) != view['source_image_size']:
                    raise ValueError('Original source size differs')
            expected_bounds = [view['pixel_bbox'][i]*1000/(w if i % 2 == 0 else h) for i in range(4)]
            if max(abs(x-y) for x, y in zip(expected_bounds, view['source_bbox'])) > 1e-6:
                raise ValueError('Crop source registration differs')
            checked.add(row['images'][0])
        a, b, c, d = view['source_bbox']
        target = row['target']
        candidates = []
        partial = False
        for obj in annotation['objects']:
            x0, y0, x1, y1 = obj['bbox']
            if obj['category'] != target['category']:
                continue
            intersects = min(c, x1) > max(a, x0) and min(d, y1) > max(b, y0)
            contains = x0 >= a-.01 and y0 >= b-.01 and x1 <= c+.01 and y1 <= d+.01
            if intersects and not contains:
                partial = True
            if contains:
                candidates.append({'category': obj['category'], 'bbox': [(x0-a)*1000/(c-a), (y0-b)*1000/(d-b),
                                                                       (x1-a)*1000/(c-a), (y1-b)*1000/(d-b)]})
        def same(obj, other):
            return obj['category'] == other['category'] and max(abs(x-y) for x, y in zip(obj['bbox'], other['bbox'])) < .02
        if target['kind'] == 'classify':
            if len(target['objects']) != 1 or not any(same(target['objects'][0], obj) for obj in candidates):
                raise ValueError('Classifier target differs from source class/geometry')
        elif target['kind'] == 'locate':
            if partial or len(candidates) != len(target['objects']) or any(not any(same(obj, other) for other in candidates) for obj in target['objects']):
                raise ValueError('Crop inventory differs or hides a partial requested-class object')
        else:
            raise ValueError('Undeclared crop curriculum task')
    return {'examples_recomputed': len(records), 'unique_pixel_crops_checked': len(checked),
            'source_plans': len(sources), 'all_source_hashes_and_registration_checked': True,
            'human_reviewed': False, 'independent_human_truth_claim': False}


def inspected_router_regressions():
    from tools.free_agent_grounding_remote import unpack
    from tools.free_agent_real_data import contract, router_target
    validation = unpack('validation')
    closed = mounted('external-router-results')
    records = list(data.read_rows(closed / 'adapter-predictions.jsonl'))
    ids = {r['id'] for r in records}
    originals = {r['id']: r for r in data.read_rows(validation / 'qa/validation.jsonl') if r['id'] in ids}
    raw_exact, compiled_exact, statuses = 0, 0, {}
    for prediction in records:
        row = originals[prediction['id']]
        expected = router_target(row)
        raw_exact += data.case_metrics(prediction, expected, 'router', contract())['exact_target']
        proof = row['provenance']
        context = g.public_context(row['question'], row['query_region'], source_id=row['source_id'],
                                   source_image_sha256=proof['source_image_sha256'], image_size=proof['image_size'],
                                   source_kind=proof['source_kind'], coverage=proof['coverage'])
        compiled = g.compile_program(prediction.get('output', ''), context)
        compiled_exact += compiled['program'] == expected
        statuses[compiled['status']] = statuses.get(compiled['status'], 0)+1
    return {'cases': len(records), 'raw_teacher_exact': raw_exact, 'compiled_teacher_exact': compiled_exact,
            'compiled_statuses': statuses, 'previously_inspected_regression_only': True,
            'historical_scores_modified': False, 'not_independent_semantic_review': True,
            'actual_algorithm_execution_claimed': False, 'heldout_gold_exported': False}


def cpu_admit(out, expected):
    env.remote_guard()
    import torch
    from PIL import Image
    start = time.monotonic()
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    receipt = {'protocol': g.PROTOCOL, 'status': 'admitting', 'paid_spend_eur': 0,
               'models_loaded': False, 'qualified': False}
    try:
        root, _ = verify_prepared()
        receipt['prepared_receipt_sha256'] = env.digest(root / 'receipt.json')
        receipt['independent_bank_audit'] = independent_bank_audit(root)
        receipt['inspected_router_regressions'] = inspected_router_regressions()
        receipt['adapters'] = verify_adapters(expected)
        wheels = mounted('free-agent-results/training-wheels')
        env.verify_environment(wheels / 'environment-lock.json')
        receipt['environment_lock_sha256'] = env.digest(wheels / 'environment-lock.json')
        training.offline_boundary()
        receipt['actual_hf_fixtures'] = {'dtype': training.cpu_peft_dtype_fixture(),
                                        'probe': training.cpu_output_probe_autocast_fixture(),
                                        'hash': training.cpu_adapter_hash_fixture()}
        signatures = {}
        for task in data.TASKS:
            model = mounted('free-agent-models/' + task)
            env.verify_model(task, model)
            processor = processor_for(task, model)
            signatures[task] = {}
            if task == 'vision':
                cohort = list(data.read_rows(root / 'bank/cohort-512.jsonl'))
                receipt['training_masks'] = mask_admission(task, cohort, root, processor)
            for phase in ('A', 'B'):
                packet_root = root / ('packet-' + phase)
                for row in read(packet_root / 'inputs.json')['inputs']:
                    if task == 'router':
                        batch = processor_batch(processor, task, row['router_prompt'])
                        signatures[task][row['id']] = batch_signature(batch)
                    else:
                        for arm, views in row['arms'].items():
                            for item in views:
                                with Image.open(env.safe_file(packet_root, item['image'])) as image:
                                    batch = processor_batch(processor, task, item['messages'], image.convert('RGB'))
                                signatures[task][item['view']['view_id']] = batch_signature(batch)
            if max(s['input_tokens'] for s in signatures[task].values()) + 512 > 4096:
                raise ValueError('Complete native prefix/output exceeds 4096; no truncation')
        if torch.cuda.is_initialized():
            raise RuntimeError('CPU admission initialized CUDA')
        env.dump(out / 'prefixes.json', signatures)
        receipt.update(status='admitted_cpu_only', prefixes_sha256=env.digest(out / 'prefixes.json'),
                       truncation_enabled=False, maximum_context=4096, model_call_seconds=14,
                       whole_case_seconds=45, calls_per_case_max=3)
    except BaseException as exc:
        import traceback
        receipt.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        receipt['seconds'] = time.monotonic()-start
        env.dump(out / 'receipt.json', receipt)
    return receipt


def generate(model, processor, batch, device, seconds):
    import torch
    from transformers import LogitsProcessor
    class Finite(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if bool(torch.isnan(scores).any()) or bool(torch.isposinf(scores).any()) or not bool(torch.isfinite(scores).any()):
                raise RuntimeError('Nonfinite model logits')
            return scores
    native = native_generation_tokens(processor)
    count = int(batch['input_ids'].shape[-1])
    batch = {key: value.to('cuda:' + str(device)) for key, value in batch.items()}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        output = model.generate(**batch, max_new_tokens=512, do_sample=False, temperature=None, top_p=None, top_k=None,
                                max_time=seconds, logits_processor=[Finite()], use_cache=True, **native)
    tokens = output[0, count:]
    return {'status': 'answered' if tokens.numel() and int(tokens[-1]) == native['eos_token_id'] else 'truncated',
            'output': processor.decode(tokens, skip_special_tokens=True) if not hasattr(processor, 'tokenizer') else processor.tokenizer.decode(tokens, skip_special_tokens=True),
            'input_tokens': count, 'generated_tokens': int(tokens.numel())}


def gpu_compare(out, expected_cpu, whole_deadline):
    """One router proposal shared by matched arms; specialists on separate cards."""
    env.remote_guard()
    import torch
    from PIL import Image
    from jsonschema import Draft202012Validator
    root, _ = verify_prepared()
    cpu = mounted('grounding-v2-admission')
    admission = read(cpu / 'receipt.json')
    if env.digest(cpu / 'receipt.json') != expected_cpu or admission['status'] != 'admitted_cpu_only':
        raise ValueError('Exact CPU model/prefix admission required')
    if env.digest(root / 'receipt.json') != admission['prepared_receipt_sha256'] or env.digest(cpu / 'prefixes.json') != admission['prefixes_sha256']:
        raise ValueError('Admitted preparation/prefixes changed')
    verify_adapters(admission['adapters'])
    env.verify_environment(mounted('free-agent-results/training-wheels/environment-lock.json'))
    for task in data.TASKS:
        env.verify_model(task, mounted('free-agent-models/' + task))
    if torch.cuda.device_count() != 2 or any(torch.cuda.get_device_capability(i) != (7, 5) for i in range(2)):
        raise ValueError('Two separately bounded T4 devices required')
    training.offline_boundary()
    models = {}
    for task, device in (('router', 1), ('vision', 0)):
        models[task] = load_model(task, mounted('free-agent-models/' + task), mounted(f'external-{task}-results/adapter'), device=device)
        if torch.cuda.memory_reserved(device) > 13*1024**3 or torch.cuda.mem_get_info(device)[0] < 2*1024**3:
            raise RuntimeError('Per-card model residency exceeds admitted margin')
    prefixes = read(cpu / 'prefixes.json')
    packet_root = root / 'packet-A'
    rows = read(packet_root / 'inputs.json')['inputs']
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    records = []
    def call(task, key, turns, image, device, allowance):
        model, processor = models[task]
        batch = processor_batch(processor, task, turns, image)
        signature = batch_signature(batch)
        if signature != prefixes[task][key]:
            raise ValueError('Actual native token/image prefix differs from CPU admission')
        start = time.monotonic()
        result = generate(model, processor, batch, device, min(14, allowance))
        result.update(seconds=time.monotonic()-start, prefix_signature=signature)
        if torch.cuda.memory_reserved(device) > 13*1024**3 or torch.cuda.mem_get_info(device)[0] < 2*1024**3:
            raise RuntimeError('Per-card generation memory margin exceeded')
        if result['seconds'] > allowance:
            result['status'] = 'time_limit'
        return result
    for row in rows:
        record = {key: row[key] for key in ('id', 'group_id', 'source_id', 'task', 'language', 'dataset')}
        record.update(router={'status': 'unrun'}, arms={arm: {'status': 'unrun', 'views': []} for arm in ('full', 'crop')})
        try:
            if time.monotonic() + 100 > whole_deadline:
                raise TimeoutError('Whole allocation closure margin reached')
            record['router'] = call('router', row['id'], row['router_prompt'], None, 1, 14)
            record['compiled'] = g.compile_program(record['router']['output'], row['context'])
            for arm in ('full', 'crop'):
                # Shared proposal charged to BOTH arms. Each arm has its own
                # 45s active case envelope; common model loading is whole-job.
                begin = time.monotonic()
                active = record['router']['seconds']
                result = record['arms'][arm]
                for index, item in enumerate(row['arms'][arm]):
                    remaining = 45-active-(time.monotonic()-begin)
                    if remaining < 1 or time.monotonic()+20 > whole_deadline:
                        raise TimeoutError('Matched case/allocation time limit')
                    raw, view = g.execute_crop(env.safe_file(packet_root, row['source']), row['context'],
                                              g.choose_views(row['context'], arm)[index], item['view']['view_id'])
                    # Replaying integer source bounds may incur roundoff; the
                    # actual pixels and complete transform must match exactly.
                    if view != item['view'] or g.sha(raw) != item['view']['raster_sha256']:
                        raise ValueError('Real crop tool differs from admitted raster/transform')
                    with Image.open(io.BytesIO(raw)) as image:
                        response = call('vision', view['view_id'], item['messages'], image.convert('RGB'), 0, min(14, remaining))
                    response['view'] = view
                    response['generation_status'] = response['status']
                    try:
                        if response['status'] != 'answered':
                            raise ValueError('Required view did not complete')
                        parsed = training.finite_json(response['output'])
                        Draft202012Validator(corpus_schema()).validate(parsed)
                        required = 'locate' if row['task'] == 'count' else row['task']
                        if parsed['kind'] != required:
                            raise ValueError('Wrong specialist task')
                        response['parsed'] = parsed
                    except Exception as exc:
                        response.update(status='invalid', reason=str(exc))
                    result['views'].append(response)
                result['seconds'] = active+time.monotonic()-begin
                if result['seconds'] > 45:
                    result.update(status='time_limit', answer=None)
                elif row['task'] in ('locate', 'count'):
                    inventory = g.merge_inventory(result['views'], category_name=g.parse_request(row['context'])['category'])
                    result.update(status=inventory['status'], inventory=inventory)
                else:
                    response = result['views'][0]
                    if response['status'] == 'answered':
                        try:
                            answer, provenance = g.source_answer(response['parsed'], row['context'], response['view'])
                            result.update(status='candidate', answer=answer, field_provenance=provenance)
                        except (ValueError, KeyError, TypeError) as exc:
                            result.update(status='invalid', reason=str(exc))
                    else:
                        result['status'] = response['status']
                result['full_agent_route_admitted'] = record['router']['status'] == 'answered' and record['compiled']['status'] in ('compiled', 'capability_unavailable')
                result['policy'] = 'fixed_public_crop_fallback; unavailable native algorithms are not executed'
        except Exception as exc:
            record['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        records.append(record)
        data.write_rows(out / 'predictions.jsonl', records)
        print(json.dumps({'case': row['id'], 'arms': {arm: r['status'] for arm, r in record['arms'].items()}}), flush=True)
    receipt = {'protocol': g.PROTOCOL, 'status': 'closed', 'cases': len(records),
               'predictions_sha256': env.digest(out / 'predictions.jsonl'), 'cpu_receipt_sha256': expected_cpu,
               'per_card_peak_reserved_bytes': [torch.cuda.max_memory_reserved(i) for i in range(2)],
               'paid_spend_eur': 0, 'training_performed': False, 'qualified': False}
    env.dump(out / 'receipt.json', receipt)
    return receipt


def corpus_schema():
    from tools.free_agent_real_data import ANSWER_SCHEMA
    return ANSWER_SCHEMA
