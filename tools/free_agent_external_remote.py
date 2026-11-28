"""Private CPU admission, bounded external LoRA pilot and closed CPU scoring.

This explicit path never relabels external data as owned or weakens the original
trainer's admission/ledger. Only admitted numerical HF/PEFT/TRL helpers are reused.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback
from types import SimpleNamespace

from tools import free_agent_environment as env
from tools import free_agent_external as data
from tools import free_agent_train as training


def mounted(relative):
    root = Path('/kaggle/input')
    matches = {p.resolve() for prefix in ('kernels/*/*/', 'notebooks/*/*/', 'datasets/*/*/', '*/')
               for p in root.glob(prefix + relative)}
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one private mount for {relative}')
    return matches.pop()


def training_config(task, admission):
    cfg = training.config(task)
    # schemafull here names the already verified FP32/AMP numerical policy only;
    # external allocation and data admissions are separately enforced below.
    cfg.update(protocol=data.PROTOCOL, data_protocol=data.DATA_PROTOCOL,
               numerical_policy_reused='schemafull-fp32-masters-amp128', execution_profile='schemafull',
               accumulation=4, max_steps=32 if task == 'router' else 20, warmup_steps=2,
               max_tokens=admission['token_cap'], soft_training_seconds=720,
               job_wall_seconds=2100, allocation_wall_seconds=data.HARD_JOB_SECONDS,
               checkpoint_steps=8, checkpoint_seconds=180, amp_initial_scale=128.0)
    for obsolete in ('context_cap_evidence', 'public_schema_conditioning', 'profile_limits'):
        cfg.pop(obsolete, None)
    cfg['external_allocation_device_seconds'] = data.DEVICE_SECONDS_PER_JOB
    return cfg


def processor_for(task, model_root):
    from transformers import AutoProcessor, AutoTokenizer
    if task == 'router':
        processor = AutoTokenizer.from_pretrained(str(model_root), local_files_only=True, trust_remote_code=False)
    else:
        processor = AutoProcessor.from_pretrained(str(model_root), local_files_only=True, trust_remote_code=False,
                                                 min_pixels=65536, max_pixels=262144)
    tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    return processor


def mask_admission(task, rows, root, processor):
    import torch
    from trl.chat_template_utils import get_training_chat_template, has_generation_markers
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling, DataCollatorForVisionLanguageModeling
    tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    native = processor.chat_template
    template = native
    if task == 'vision' and not has_generation_markers(native):
        template = get_training_chat_template(processor)
    if task == 'router':
        dataset = [training.prepare_router_example(processor, row) for row in rows]
        collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id)
    else:
        dataset = training.project_dataset(task, rows, root)
        collator = DataCollatorForVisionLanguageModeling(processor=processor, assistant_only_loss=True,
                                                        completion_only_loss=False, max_length=None, chat_template=template)
    holder = SimpleNamespace(train_dataset=dataset, processing_class=processor, data_collator=collator, chat_template=template)
    cfg = {**training.config(task), 'max_tokens': 4096}
    report = training.check_dataset_masks(holder, rows, cfg)
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU token admission unexpectedly initialized CUDA')
    report.update(native_template_sha256=hashlib.sha256(native.encode()).hexdigest(),
                  training_template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                  truncation_enabled=False, models_loaded=False)
    return report


def cpu_prepare(out):
    env.remote_guard()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    receipt = {'schema': data.PROTOCOL, 'stage': 'cpu-admission', 'status': 'preparing',
               'paid_spend_eur': 0, 'gpu_requested': False, 'models_loaded': False,
               'training_performed': False, 'qualified': False, 'tasks': {}}
    start = time.monotonic()
    try:
        package_root = mounted('real-data-preparation')
        independent = mounted('final-data-audit/receipt.json')
        if (env.digest(package_root / 'dataset/manifest.json') != data.CORPUS_MANIFEST
                or env.digest(package_root / 'package-receipt.json') != data.PACKAGE_RECEIPT
                or env.digest(independent) != data.INDEPENDENT_RECEIPT):
            raise ValueError('Corpus or final independent audit differs from the accepted packet')
        audit = json.loads(independent.read_text())
        if audit['status'] != 'passed' or audit['source_exclusion_audit']['overlap_matches'] != 0:
            raise ValueError('Final independent source exclusion admission is required')
        packages = json.loads((package_root / 'package-receipt.json').read_text())
        receipt['corpus_manifest_sha256'] = data.CORPUS_MANIFEST
        receipt['independent_audit_sha256'] = data.INDEPENDENT_RECEIPT
        roots = {}
        for split in ('train', 'validation'):
            root = Path('/tmp') / ('external-verified-' + split)
            receipt.setdefault('archive_checks', {})[split] = data.unpack_verified(
                package_root / packages[split]['path'], packages[split], split, root)
            roots[split] = root
            print(json.dumps({'stage': 'verified_external_archive', 'split': split}), flush=True)
        train_groups, val_groups = set(), set()
        for split, groups in (('train', train_groups), ('validation', val_groups)):
            for row in data.read_rows(roots[split] / 'qa' / f'{split}.jsonl'):
                groups.add(row['group_id'])
        if train_groups & val_groups:
            raise ValueError('Source project groups overlap between training and validation')
        wheels = mounted('free-agent-results/training-wheels')
        env.verify_environment(wheels / 'environment-lock.json')
        receipt['environment_lock_sha256'] = env.digest(wheels / 'environment-lock.json')
        training.offline_boundary()
        for task in data.TASKS:
            model = mounted(f'free-agent-models/{task}')
            env.verify_model(task, model)
            selected = {}
            reports = {}
            destination = out / task
            for split, count in (('train', data.TRAIN_SIZE[task]), ('validation', data.PROBE_SIZE)):
                rows, balance = data.select_balanced(
                    data.read_rows(roots[split] / task / f'{split}.jsonl'), count, split)
                selected[split], reports[split] = rows, balance
                manifest = json.loads((roots[split] / 'manifest.json').read_text())
                data.bind_selected_questions(roots[split], rows)
                for row in rows:
                    data.validate_selected(row, task, roots[split], manifest)
            # Complete targets are used on CPU only for loss-mask/length admission.
            # Only answer-blind inputs/images are delivered for GPU validation.
            processor = processor_for(task, model)
            train_masks = mask_admission(task, selected['train'], roots['train'], processor)
            heldout_masks = mask_admission(task, selected['validation'], roots['validation'], processor)
            maximum = max(train_masks['maximum_processed_tokens'], heldout_masks['maximum_processed_tokens'])
            cap = math.ceil(maximum / 128) * 128
            output_cap = math.ceil((heldout_masks['maximum_supervised_tokens'] + 32) / 64) * 64
            if cap > 4096 or output_cap > 1536:
                raise ValueError('Selected examples exceed the predeclared complete-context/output ceiling')
            rows = selected['train']
            data.write_rows(destination / 'train.jsonl', rows)
            probes = [data.public_input(row, task) for row in selected['validation']]
            env.dump(destination / 'public-validation.json', {'inputs': probes, 'split': 'validation',
                                                            'selection_uses_answers_or_model_outputs': False})
            for split in ('train', 'validation'):
                if task == 'vision':
                    for row in selected[split]:
                        for relative in row['images']:
                            target = destination / relative
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(env.safe_file(roots[split], relative), target)
            shutil.copyfile(roots['train'] / 'contracts.json', destination / 'contracts.json')
            for notice in (roots['train'] / 'licenses').rglob('*'):
                if notice.is_file():
                    target = destination / 'licenses' / notice.relative_to(roots['train'] / 'licenses')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(notice, target)
            files = {p.relative_to(destination).as_posix(): env.digest(p) for p in destination.rglob('*') if p.is_file()}
            admission = {'schema': data.PROTOCOL, 'task': task, 'status': 'admitted_cpu_only',
                         'data_protocol': data.DATA_PROTOCOL, 'corpus_manifest_sha256': data.CORPUS_MANIFEST,
                         'independent_audit_sha256': data.INDEPENDENT_RECEIPT,
                         'environment_lock_sha256': receipt['environment_lock_sha256'],
                         'model_receipt_sha256': env.digest(model / 'model-receipt.json'),
                         'train_balance': reports['train'], 'validation_balance': reports['validation'],
                         'train_masks': train_masks, 'heldout_masks': heldout_masks, 'token_cap': cap,
                         'generation_max_new_tokens': output_cap, 'generation_case_seconds': 14,
                         'generation_mode_budget_seconds': 550, 'files': files,
                         'training_ids': [r['id'] for r in selected['train']],
                         'validation_ids': [r['id'] for r in selected['validation']],
                         'internal_test_used': False, 'heldout_gold_delivered_to_gpu': False,
                         'truncation_enabled': False, 'human_reviewed': False, 'qualified': False}
            env.dump(destination / 'admission.json', admission)
            receipt['tasks'][task] = {'status': admission['status'], 'train_count': len(rows),
                                      'validation_count': len(probes), 'token_cap': cap,
                                      'generation_max_new_tokens': output_cap,
                                      'admission_sha256': env.digest(destination / 'admission.json')}
            print(json.dumps({'stage': 'external_cpu_task', 'task': task, **receipt['tasks'][task]}), flush=True)
        receipt['status'] = 'admitted_both_cpu_only'
    except BaseException as exc:
        receipt.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        receipt['seconds'] = time.monotonic() - start
        env.dump(out / 'receipt.json', receipt)
    return receipt


def verify_pilot(root, task):
    root = Path(root)
    admission = json.loads((root / 'admission.json').read_text())
    if (admission['schema'] != data.PROTOCOL or admission['status'] != 'admitted_cpu_only'
            or admission['task'] != task or admission['corpus_manifest_sha256'] != data.CORPUS_MANIFEST
            or admission['independent_audit_sha256'] != data.INDEPENDENT_RECEIPT
            or admission['internal_test_used'] is not False or admission['heldout_gold_delivered_to_gpu'] is not False
            or admission['truncation_enabled'] is not False):
        raise ValueError('Explicit external CPU admission is missing')
    for relative, expected in admission['files'].items():
        if env.digest(env.safe_file(root, relative)) != expected:
            raise ValueError('CPU-admitted pilot file changed')
    train_rows = list(data.read_rows(root / 'train.jsonl'))
    inputs = json.loads((root / 'public-validation.json').read_text())['inputs']
    if ([r['id'] for r in train_rows] != admission['training_ids']
            or [r['id'] for r in inputs] != admission['validation_ids']
            or len(train_rows) != data.TRAIN_SIZE[task] or len(inputs) != data.PROBE_SIZE
            or {r['group_id'] for r in train_rows} & {r['group_id'] for r in inputs}):
        raise ValueError('Training/validation selection or source separation changed')
    return admission, train_rows, inputs


def predictions(model, processor, task, inputs, root, mode, admission, out):
    result = []
    start = time.monotonic()
    model.eval()
    for row in inputs:
        record = {key: row[key] for key in ('id', 'group_id', 'source_id', 'split', 'language', 'task', 'dataset')}
        record.update(mode=mode, status='not_run_budget', output='')
        remaining = admission['generation_mode_budget_seconds'] - (time.monotonic() - start)
        if remaining >= admission['generation_case_seconds']:
            try:
                record.update(generate_external(model, processor, task, row, mode, root, admission))
            except Exception as exc:
                record.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        result.append(record)
        data.write_rows(out, result)
        print(json.dumps({'stage': 'external_prediction', 'model': task, 'mode': mode,
                          'case': len(result), 'status': record['status']}), flush=True)
    return result


def generate_external(model, processor, task, row, mode, root, admission):
    from contextlib import nullcontext
    import torch
    from tools.free_agent_adapter_evaluate_remote import native_generation_tokens
    if task == 'router':
        batch = processor.apply_chat_template(row['prompt'], tokenize=True, add_generation_prompt=True,
                                              enable_thinking=False, return_dict=True, return_tensors='pt', truncation=False)
    else:
        from PIL import Image
        from trl.data_utils import prepare_multimodal_messages
        with Image.open(env.safe_file(root, row['images'][0])) as image:
            messages = prepare_multimodal_messages(row['messages'], images=[image.convert('RGB')])
            batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False, return_dict=True, return_tensors='pt', truncation=False)
    count = batch['input_ids'].shape[-1]
    if count > admission['token_cap']:
        raise ValueError('Validation prompt exceeds the admitted actual context')
    batch = {key: value.to('cuda:0') for key, value in batch.items()}
    tokens = native_generation_tokens(processor)
    context = model.disable_adapter() if mode == 'base' else nullcontext()
    with context, torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        output = model.generate(**batch, **tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                                use_cache=True, max_new_tokens=admission['generation_max_new_tokens'],
                                max_time=admission['generation_case_seconds'])
    continuation = output[0, count:]
    tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    ended = bool(continuation.numel()) and int(continuation[-1]) == tokens['eos_token_id']
    return {'status': 'answered' if ended else 'truncated',
            'output': tokenizer.decode(continuation, skip_special_tokens=True),
            'input_tokens': int(count), 'generated_tokens': int(continuation.numel())}


def gpu_train(task, out, registry_path, expected_admission):
    env.remote_guard()
    started = time.monotonic()
    registry = json.loads(Path(registry_path).read_text())
    allocation = data.verify_allocation(registry, task, datetime.now(timezone.utc))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    receipt = {'schema': data.PROTOCOL, 'stage': 'gpu-pilot', 'task': task, 'status': 'preparing',
               'paid_spend_eur': 0, 'qualified': False, 'training_started': False,
               'allocation': allocation, 'allocation_registry_sha256': env.digest(registry_path)}
    try:
        root = mounted('external-pilot-admission/' + task)
        if env.digest(root / 'admission.json') != expected_admission:
            raise ValueError('Frozen task CPU admission changed')
        admission, rows, inputs = verify_pilot(root, task)
        wheels = mounted('free-agent-results/training-wheels')
        model_root = mounted('free-agent-models/' + task)
        if (env.digest(wheels / 'environment-lock.json') != admission['environment_lock_sha256']
                or env.digest(model_root / 'model-receipt.json') != admission['model_receipt_sha256']):
            raise ValueError('Actual model/environment differs from the CPU admission')
        env.verify_environment(wheels / 'environment-lock.json')
        env.verify_model(task, model_root)
        receipt['allocated_devices'] = training.allocated_devices()
        receipt['cpu_admission_sha256'] = expected_admission
        env.dump(out / 'receipt.json', receipt)
        training.offline_boundary()
        import torch
        from transformers import set_seed
        from transformers.trainer_utils import get_last_checkpoint
        if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (7, 5):
            raise ValueError('Admitted T4 SM75 required')
        set_seed(49)
        cfg = training_config(task, admission)
        model, processor, parameters = training.load_training_model(cfg, model_root)
        initial = training.adapter_values_sha256(model)
        receipt.update(configuration=cfg, parameters=parameters, initial_adapter_values_sha256=initial)
        predictions(model, processor, task, inputs, root, 'base', admission, out / 'base-predictions.jsonl')
        model.train()
        dataset = training.project_dataset(task, rows, root, processor)
        binding = data.identity({'admission': expected_admission, 'config': cfg, 'registry': env.digest(registry_path)})
        train_start = time.monotonic()
        callback = training.safety_callback(cfg, train_start, 0, binding, smoke=True)
        trainer = training.make_trainer(cfg, model, processor, dataset, out / 'checkpoints', callback)
        receipt['loss_mask_admission'] = training.check_dataset_masks(trainer, rows, cfg)
        receipt['training_started'] = True
        env.dump(out / 'receipt.json', receipt)
        trainer.train()
        checkpoint = get_last_checkpoint(str(out / 'checkpoints'))
        if checkpoint is None or callback.gradient_checks < 1:
            raise RuntimeError('No finite-gradient optimizer checkpoint')
        info = training.checkpoint_binding(checkpoint, binding)
        before = training.output_probe(model, processor, trainer)
        del trainer, model, processor
        gc.collect()
        torch.cuda.empty_cache()
        model, processor, _ = training.load_training_model(cfg, model_root, checkpoint)
        callback = training.safety_callback(cfg, train_start, 0, binding, smoke=False, expected_resume_step=info['global_step'])
        trainer = training.make_trainer(cfg, model, processor, dataset, out / 'checkpoints', callback, resume_checkpoint=checkpoint)
        after = training.output_probe(model, processor, trainer)
        if not torch.allclose(torch.tensor(before), torch.tensor(after), rtol=1e-4, atol=1e-4):
            raise RuntimeError('Same-runtime checkpoint save/reload parity failed')
        trainer.train(resume_from_checkpoint=checkpoint)
        if trainer.state.global_step <= info['global_step'] or callback.gradient_checks < 1 or not callback.resume_step_verified:
            raise RuntimeError('Full optimizer/scaler/RNG resume did not complete a finite step')
        final = training.adapter_values_sha256(model)
        if final == initial:
            raise RuntimeError('Pilot adapter values did not change')
        export = out / 'adapter'
        trainer.save_model(str(export))
        processor.save_pretrained(str(export))
        receipt.update(global_step=trainer.state.global_step, adapter_weights_changed=True,
                       final_adapter_values_sha256=final, save_reload_parity=True,
                       optimizer_state_resume_exercised=True, finite_gradient_checks_after_resume=callback.gradient_checks,
                       stop_reason=callback.stop_reason or 'max_steps',
                       adapter_files={p.name: env.digest(p) for p in export.iterdir() if p.is_file()},
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
        env.dump(out / 'receipt.json', receipt)
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
        predictions(model, processor, task, inputs, root, 'adapter', admission, out / 'adapter-predictions.jsonl')
        receipt['closed_predictions'] = {mode: env.digest(out / f'{mode}-predictions.jsonl') for mode in ('base', 'adapter')}
        receipt['status'] = 'trained_exported_predictions_closed'
        receipt['full_epoch_or_convergence_claim'] = False
    except BaseException as exc:
        receipt.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        receipt['seconds'] = time.monotonic() - started
        env.dump(out / 'receipt.json', receipt)
    return receipt


def score(task, prediction_root, out):
    """Only a later CPU process opens canonical validation targets after closure."""
    env.remote_guard()
    prediction_root = Path(prediction_root)
    receipt = json.loads((prediction_root / 'receipt.json').read_text())
    if receipt['status'] != 'trained_exported_predictions_closed':
        raise ValueError('Both matched prediction files must be closed before scoring')
    admitted = mounted('external-pilot-admission/' + task)
    admission, _, inputs = verify_pilot(admitted, task)
    if env.digest(admitted / 'admission.json') != receipt['cpu_admission_sha256']:
        raise ValueError('Evaluation and training admissions differ')
    package_root = mounted('real-data-preparation')
    packages = json.loads((package_root / 'package-receipt.json').read_text())
    if env.digest(package_root / 'package-receipt.json') != data.PACKAGE_RECEIPT:
        raise ValueError('Evaluation source package receipt changed')
    root = Path('/tmp') / ('external-score-validation-' + task)
    data.unpack_verified(package_root / packages['validation']['path'], packages['validation'], 'validation', root)
    wanted = set(admission['validation_ids'])
    gold = {r['id']: r for r in data.read_rows(root / task / 'validation.jsonl') if r['id'] in wanted}
    if set(gold) != wanted:
        raise ValueError('A fixed evaluation target is missing')
    contract = json.loads((root / 'contracts.json').read_text())
    scores, summaries = [], {}
    for mode in ('base', 'adapter'):
        path = prediction_root / f'{mode}-predictions.jsonl'
        if env.digest(path) != receipt['closed_predictions'][mode]:
            raise ValueError('Closed predictions changed')
        records = list(data.read_rows(path))
        if [r['id'] for r in records] != [r['id'] for r in inputs] or any(r['mode'] != mode for r in records):
            raise ValueError('Closed prediction sequence is incomplete or changed')
        strata = defaultdict(list)
        for record in records:
            expected = gold[record['id']]
            if data.public_input(expected, task) != next(r for r in inputs if r['id'] == record['id']):
                raise ValueError('Evaluation public input differs from canonical source')
            metrics = data.case_metrics(record, expected['target'], task, contract)
            scored = {**record, 'metrics': metrics}
            scores.append(scored)
            for key in ('all', 'source/' + record['dataset'], 'task/' + record['task'], 'language/' + record['language'],
                        'source-task/' + record['dataset'] + '/' + record['task']):
                strata[key].append(scored)
        summaries[mode] = {}
        for key, group in strata.items():
            value = {'cases': len(group), 'statuses': dict(Counter(r['status'] for r in group))}
            for metric in ('strict_json', 'schema_valid', 'exact_target', 'count_exact', 'value_exact'):
                eligible = [r['metrics'][metric] for r in group if metric in r['metrics']]
                if eligible:
                    value[metric] = {'correct': sum(eligible), 'total': len(eligible)}
            objects = [r['metrics'] for r in group if 'matched_objects' in r['metrics']]
            if objects:
                value['object_recall_iou50'] = {'matched': sum(r['matched_objects'] for r in objects),
                                               'expected': sum(r['expected_objects'] for r in objects)}
                value['object_precision_iou50'] = {'matched': sum(r['matched_objects'] for r in objects),
                                                  'proposed': sum(r['proposed_objects'] for r in objects)}
            summaries[mode][key] = value
    result = {'schema': data.PROTOCOL, 'task': task, 'status': 'closed_matched_component_comparison',
              'paid_spend_eur': 0, 'qualified': False, 'human_reviewed': False,
              'evaluation_split': 'validation', 'internal_test_used': False,
              'cpu_admission_sha256': receipt['cpu_admission_sha256'],
              'training_receipt_sha256': env.digest(prediction_root / 'receipt.json'), 'summaries': summaries}
    data.write_rows(Path(out) / 'scored-predictions.jsonl', scores)
    env.dump(Path(out) / 'results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train', 'score'))
    parser.add_argument('--task', choices=data.TASKS)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allocation-registry', type=Path)
    parser.add_argument('--admission-sha256')
    parser.add_argument('--prediction-root', type=Path)
    args = parser.parse_args()
    os.environ['PLANPROOF_TRAIN_EXECUTION_PROFILE'] = 'schemafull'
    if args.stage == 'prepare':
        result = cpu_prepare(args.out)
    elif args.stage == 'train':
        result = gpu_train(args.task, args.out, args.allocation_registry, args.admission_sha256)
    else:
        result = score(args.task, args.prediction_root, args.out)
    print(json.dumps({'status': result['status'], 'paid_spend_eur': 0}), flush=True)


if __name__ == '__main__':
    main()
