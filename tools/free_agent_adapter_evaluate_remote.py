"""Three-stage owned-data adapter diagnostic; private remote execution only.

prepare-inputs projects the existing fixed four-row selector into an answer-blind
packet. predict reads only that packet plus pinned model/adapter resources. score
opens the original owned targets only after all matched predictions are closed.
No stage trains, downloads weights, selects on answers or claims qualification.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import re
import signal
import time

from tools import free_agent_environment as environment
from tools import free_agent_train as training
from tools import free_agent_prompt_contract as prompting
from tools.free_agent_remote import digest, dump, remote_guard

DATA_MANIFEST_SHA256 = 'dec0a911f1a220f58943c503716d15e55ac9654ae55b6100875a114e5658d914'
GENERATION_SECONDS = 120
CASE_SECONDS = 14
WHOLE_SECONDS = 570
IDENTITY_KEYS = ('id', 'group_id', 'scene_family', 'split', 'language')
SPLITS = ('training_source_validation', 'training_source_test')
STATUSES = {'answered', 'truncated', 'failed', 'timed_out', 'not_run_budget'}
DIAGNOSTIC_POLICY = {
    'router': [(f'q{index}', name, 'en' if index % 2 == 0 else 'de') for index, name in enumerate((
        'count_all_request', 'count_scoped_request', 'count_excluding_request', 'printed_area_request',
        'derived_area_request', 'text_request', 'toilet_count_request', 'room_99_99_request'))],
    'vision': [('visual-00', 'visual_number', 'en'), ('visual-01', 'visual_label', 'de'),
               ('visual-02', 'visual_area', 'en'), ('visual-03', 'visual_symbol', 'de'),
               ('inventory-0-window', 'inventory_window', 'en'), ('inventory-0-toilet', 'inventory_toilet', 'en'),
               ('inventory-1-door', 'inventory_door', 'de'), ('inventory-1-toilet', 'inventory_toilet', 'de')],
}
DIAGNOSTIC_POLICY_SHA256 = prompting.sha256(DIAGNOSTIC_POLICY)
V3_DECODING_PROTOCOL = 'planproof-expanded-matched-generous-decoding-v1'


def v3_decoding_contract(task):
    if task not in ('router', 'vision'):
        raise ValueError('Unknown matched decoding task')
    body = {'protocol': V3_DECODING_PROTOCOL, 'task': task, 'case_seconds': 30, 'generation_seconds': 960,
            'helper_seconds': 1200, 'max_new_tokens': 512, 'do_sample': False, 'enable_thinking': False,
            'source_sha256': digest(__file__)}
    return {**body, 'contract_sha256': prompting.sha256(body)}


def validate_v3_decoding_contract(task, contract):
    if contract != v3_decoding_contract(task):
        raise ValueError('V3 decoding limits/source differ from the predeclared matched contract')
    return contract


def diagnostic_descriptor(task, row):
    if task == 'router':
        match = re.search(r'-q([0-7])$', row['id'])
        return {'slot': f'q{match[1]}', 'class': DIAGNOSTIC_POLICY['router'][int(match[1])][1]} if match else None
    # The owned generator uses zero-padded00..07; retain the early single-digit
    # fixture spelling without accepting out-of-range or extra-padded indices.
    match = re.search(r'-visual-(0?[0-7])$', row['id'])
    if match:
        return {'slot': f'visual-{int(match[1]):02d}', 'class': ('visual_number', 'visual_label', 'visual_area', 'visual_symbol')[int(match[1]) % 4]}
    match = re.search(r'-inventory-([01])-(window|door|toilet)$', row['id'])
    return {'slot': f'inventory-{match[1]}-{match[2]}', 'class': f'inventory_{match[2]}'} if match else None


def select_diagnostic_inputs(task, root, manifest_path):
    """Predeclared public-ID classes, eight per source family, without targets."""
    manifest = pinned_manifest(manifest_path)
    inputs, assignments, deficits, streams = [], [], [], {}
    for split in SPLITS:
        relative = f'{task}/{split}.jsonl'
        path = environment.safe_file(root, relative)
        if digest(path) != manifest['files'][relative]:
            raise ValueError('Diagnostic source stream changed')
        streams[split] = digest(path)
        candidates = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        groups = {row['group_id'] for row in candidates}
        if len(groups) != 1 or any(row['split'] != split for row in candidates):
            raise ValueError('Balanced diagnostic requires the two frozen held-out source families')
        chosen = set()
        for slot, desired_class, language in DIAGNOSTIC_POLICY[task]:
            ranked = []
            for row in candidates:
                descriptor = diagnostic_descriptor(task, row)
                if row['id'] in chosen or descriptor is None:
                    continue
                if task == 'router' and descriptor['class'] != desired_class:
                    continue
                exact, same = descriptor['slot'] == slot, descriptor['class'] == desired_class
                preferred = row['language'] == language
                same_kind = descriptor['class'].split('_')[0] == desired_class.split('_')[0]
                rank = (0 if exact and preferred else 1 if same and preferred else 2 if exact else 3 if same
                        else 4 if same_kind and preferred else 5 if same_kind else 6 if preferred else 7)
                ranked.append((rank, row['id'], row, descriptor))
            if not ranked:
                deficits.append({'split': split, 'requested_slot': slot, 'reason': 'No remaining public source row for this class'})
                continue
            _, _, row, descriptor = min(ranked, key=lambda item: (item[0], item[1]))
            public = {key: row[key] for key in IDENTITY_KEYS}
            public['source_sha256'] = row['provenance']['source_sha256']
            if task == 'router':
                public['prompt'] = row['prompt']
            else:
                public.update(messages=[turn for turn in row['messages'] if turn['role'] in ('system', 'user')], images=row['images'])
            public_row(public, task)
            inputs.append(public)
            chosen.add(row['id'])
            assigned = {'id': row['id'], 'split': split, 'requested_slot': slot, 'requested_class': desired_class,
                        'selected_class': descriptor['class'], 'preferred_language': language, 'language': row['language'],
                        'marker_fallback': descriptor['slot'] != slot}
            assignments.append(assigned)
            if descriptor['class'] != desired_class or row['language'] != language:
                deficits.append({**assigned, 'reason': 'Preferred public class/language absent from remaining frozen public candidates'})
    return inputs, {'schema': 'planproof-adapter-probe-selection-v3', 'task': task, 'inputs': inputs,
        'stream_sha256': streams, 'requested_rows': 16, 'selected_rows': len(inputs), 'max_rows_per_group': 8,
        'groups': len({row['group_id'] for row in inputs}), 'split_counts': dict(Counter(row['split'] for row in inputs)),
        'scope': 'Balanced public-ID owned component diagnostic; two source families, not independent qualification or checkpoint selection',
        'qualified': False, 'selection_policy_sha256': DIAGNOSTIC_POLICY_SHA256,
        'slot_assignments': assignments, 'selection_deficits': deficits,
        'coverage': {'public_classes': dict(Counter(row['selected_class'] for row in assignments)),
                     'languages': dict(Counter(row['language'] for row in inputs)),
                     'distinct_source_images': len({row['source_sha256'] for row in inputs})}}


def evaluation_limits(packet):
    if packet['schema'] == 'planproof-adapter-eval-input-v3':
        contract = validate_v3_decoding_contract(packet['task'], packet.get('decoding_contract'))
        return {'generation': contract['generation_seconds'], 'whole': contract['helper_seconds']}
    return {'generation': GENERATION_SECONDS, 'whole': WHOLE_SECONDS}


def prepare_expanded_with_token_recon(task, data_root, manifest_path, out, processor, *, measured_training_max):
    """CPU processor only: measure all sixteen public prompts before fixing cap.

    Caller supplies the actual passed training-token maximum and a freshly loaded
    pinned native processor, not a model. Return a proof to store outside packet.
    """
    if type(measured_training_max) is not int or not 1 <= measured_training_max <= 4096:
        raise ValueError('A measured training-token maximum is required; no copied or guessed cap')
    manifest = pinned_manifest(manifest_path)
    path = environment.safe_file(data_root, manifest['tool_contract_path'])
    if digest(path) != manifest['files'][manifest['tool_contract_path']]:
        raise ValueError('Global output contract changed')
    public = prompting.public_conditioning_contract(task, read(path))
    rows, _ = select_diagnostic_inputs(task, data_root, manifest_path)
    measured = []
    for row in rows:
        key = 'prompt' if task == 'router' else 'messages'
        turns = prompting.condition_public_turns(task, row[key], public)
        if task == 'router':
            count = len(training.router_chat_ids(processor, turns, True))
        else:
            from PIL import Image
            from trl.data_utils import prepare_multimodal_messages
            with Image.open(environment.safe_file(data_root, row['images'][0])) as image:
                messages = prepare_multimodal_messages(turns, images=[image.convert('RGB')])
                batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_dict=True, return_tensors='pt',
                    processor_kwargs={'truncation': False, 'max_length': None})
            count = int(batch['input_ids'].shape[-1])
        if not 1 <= count <= 4096:
            raise ValueError('Expanded public prompt has an invalid or oversized token count; never truncate')
        measured.append({key: row[key] for key in IDENTITY_KEYS} | {'input_tokens': count})
    maximum = max([measured_training_max] + [row['input_tokens'] for row in measured])
    cap = math.ceil(maximum / 128) * 128
    if not measured or not 1 <= cap <= 4096:
        raise ValueError('Expanded public inputs exceed admitted context; never truncate')
    packet = prepare_packet(task, data_root, manifest_path, out, schema_conditioned=True,
                            context_tokens=cap, diagnostic_rows=16)
    verify_packet(out, task)
    return {'schema': 'planproof-expanded-public-token-recon-v1', 'task': task, 'inputs': measured,
            'conditioning_sha256': public['conditioning_sha256'], 'selection_policy_sha256': DIAGNOSTIC_POLICY_SHA256,
            'measured_training_max': measured_training_max, 'maximum_public_input_tokens': max(row['input_tokens'] for row in measured),
            'minimum_128_rounded_context_cap': cap, 'packet_sha256': digest(Path(out) / 'input-packet.json'),
            'decoding_contract': packet['decoding_contract'],
            'selected_cases': len(measured), 'actual_groups': packet['actual_groups'], 'truncation_enabled': False,
            'models_loaded': False, 'optimizer_steps': 0, 'qualified': False}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def pinned_manifest(path):
    if digest(path) != DATA_MANIFEST_SHA256:
        raise ValueError('Only the frozen owned synthetic data manifest is admitted')
    manifest = read(path)
    if manifest.get('schema') != 'planproof-owned-data-v1':
        raise ValueError('Wrong owned data schema')
    return manifest


def public_row(row, task):
    allowed = set(IDENTITY_KEYS) | {'source_sha256'} | ({'prompt'} if task == 'router' else {'messages', 'images'})
    if set(row) != allowed or row.get('split') not in SPLITS:
        raise ValueError('Input contains gold/unknown fields or an unapproved split')
    if any(not isinstance(row.get(key), str) or not row[key] for key in IDENTITY_KEYS):
        raise ValueError('Input identity is incomplete')
    if not re.fullmatch('[0-9a-f]{64}', str(row['source_sha256'])):
        raise ValueError('Input source identity is not a SHA256')
    turns = row['prompt'] if task == 'router' else row['messages']
    if not isinstance(turns, list) or not turns or not any(turn.get('role') == 'user' for turn in turns):
        raise ValueError('Source-only input lacks a user turn')
    for turn in turns:
        if set(turn) != {'role', 'content'} or turn['role'] not in ('system', 'user'):
            raise ValueError('Assistant/gold conversation turns are not public inputs')
        content = turn['content']
        if isinstance(content, str):
            continue
        if not isinstance(content, list) or any(not isinstance(item, dict) or item.get('type') not in ('text', 'image')
                or (item['type'] == 'text' and set(item) != {'type', 'text'})
                or (item['type'] == 'image' and set(item) != {'type'}) for item in content):
            raise ValueError('Unexpected image or text content payload')
    if task == 'vision' and (not isinstance(row['images'], list) or len(row['images']) != 1):
        raise ValueError('Exactly one hash-bound vision source image is required')
    return row


def prepare_packet(task, data_root, manifest_path, out, *, schema_conditioned=False, context_tokens=None, diagnostic_rows=4):
    manifest = pinned_manifest(manifest_path)
    if diagnostic_rows not in (4, 16) or (diagnostic_rows == 16 and not schema_conditioned):
        raise ValueError('Balanced 16-case V3 requires explicit schema conditioning; raw V1 remains four cases')
    rows, selected = (select_diagnostic_inputs(task, data_root, manifest_path) if diagnostic_rows == 16 else
                      training.select_probe_inputs(task, data_root, manifest_path))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    conditioning = None
    if schema_conditioned:
        contract_path = environment.safe_file(data_root, manifest['tool_contract_path'])
        if digest(contract_path) != manifest['files'].get(manifest['tool_contract_path']):
            raise ValueError('Global tool contract differs from the frozen manifest')
        public = prompting.public_conditioning_contract(task, read(contract_path))
        dump(out / 'public-contract.json', public)
        cap = context_tokens if context_tokens is not None else 1024 if task == 'router' else 1536
        if type(cap) is not int or not 1 <= cap <= 4096:
            raise ValueError('Explicit conditioned context cap must be in 1..4096; no truncation fallback')
        conditioning = {'protocol': prompting.PROTOCOL, 'conditioning_sha256': public['conditioning_sha256'],
                        'public_schema_path': 'public-contract.json', 'public_schema_sha256': digest(out / 'public-contract.json'),
                        'source_tool_contract_sha256': digest(contract_path), 'context_tokens_max': cap}
        for row in rows:
            key = 'prompt' if task == 'router' else 'messages'
            row[key] = prompting.condition_public_turns(task, row[key], public)
    elif context_tokens is not None:
        raise ValueError('Raw V1 context limits cannot be changed by conditioned protocol options')
    images = {}
    for row in rows:
        public_row(row, task)
        for relative in row.get('images', []):
            source = environment.safe_file(data_root, relative)
            if not relative.endswith('.png') or digest(source) != manifest['files'].get(relative):
                raise ValueError('Selected owned PNG does not match the frozen manifest')
            destination = out / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(source.read_bytes())
            images[relative] = digest(destination)
    if diagnostic_rows == 4:
        selected['scope'] = 'Predeclared owned component development probe; no independent qualification'
    dump(out / 'selected-inputs.json', selected)
    packet = {'schema': 'planproof-adapter-eval-input-v1', 'task': task,
              'data_manifest_sha256': digest(manifest_path), 'selection_sha256': digest(out / 'selected-inputs.json'),
              'files': images, 'requested_cases': diagnostic_rows, 'selected_cases': len(rows),
              'actual_groups': len({row['group_id'] for row in rows}),
              'split_counts': dict(Counter(row['split'] for row in rows)),
              'label_kind': 'executable_synthetic_gold', 'not_stoa': True,
              'gold_targets_in_packet': False, 'qualified': False}
    if conditioning is not None:
        packet.update(schema='planproof-adapter-eval-input-v2', conditioning=conditioning)
    if diagnostic_rows == 16:
        packet.update(schema='planproof-adapter-eval-input-v3', diagnostic_rows=16,
                      selection_policy_sha256=DIAGNOSTIC_POLICY_SHA256, decoding_contract=v3_decoding_contract(task))
    dump(out / 'input-packet.json', packet)
    return packet


def verify_packet(root, task):
    root = Path(root)
    packet = read(root / 'input-packet.json')
    packet_keys = {'schema', 'task', 'data_manifest_sha256', 'selection_sha256', 'files', 'requested_cases',
                   'selected_cases', 'actual_groups', 'split_counts', 'label_kind', 'not_stoa', 'gold_targets_in_packet', 'qualified'}
    extended = packet.get('schema') == 'planproof-adapter-eval-input-v3'
    conditioned = packet.get('schema') in ('planproof-adapter-eval-input-v2', 'planproof-adapter-eval-input-v3')
    requested, per_group = (16, 8) if extended else (4, 2)
    if conditioned:
        packet_keys.add('conditioning')
    if extended:
        packet_keys.update(('diagnostic_rows', 'selection_policy_sha256', 'decoding_contract'))
    if (packet.get('schema') not in ('planproof-adapter-eval-input-v1', 'planproof-adapter-eval-input-v2', 'planproof-adapter-eval-input-v3') or packet.get('task') != task
            or set(packet) != packet_keys
            or packet.get('data_manifest_sha256') != DATA_MANIFEST_SHA256 or packet.get('not_stoa') is not True
            or packet.get('gold_targets_in_packet') is not False or packet.get('requested_cases') != requested
            or digest(root / 'selected-inputs.json') != packet.get('selection_sha256')):
        raise ValueError('Answer-blind packet identity changed')
    if extended:
        validate_v3_decoding_contract(task, packet['decoding_contract'])
    selected = read(root / 'selected-inputs.json')
    rows = selected.get('inputs', [])
    selection_keys = {'schema', 'task', 'inputs', 'stream_sha256', 'requested_rows', 'selected_rows',
                      'max_rows_per_group', 'groups', 'split_counts', 'scope', 'qualified'}
    if extended:
        selection_keys.update(('selection_policy_sha256', 'slot_assignments', 'selection_deficits', 'coverage'))
        if packet.get('diagnostic_rows') != 16 or packet.get('selection_policy_sha256') != DIAGNOSTIC_POLICY_SHA256 or selected.get('selection_policy_sha256') != DIAGNOSTIC_POLICY_SHA256:
            raise ValueError('Balanced diagnostic policy is not the predeclared public-ID protocol')
    if (selected.get('schema') != ('planproof-adapter-probe-selection-v3' if extended else 'planproof-adapter-probe-selection-v1') or selected.get('task') != task
            or set(selected) != selection_keys
            or not 1 <= len(rows) <= requested or len({row['id'] for row in rows}) != len(rows)
            or selected.get('requested_rows') != requested or selected.get('selected_rows') != len(rows)
            or set(selected.get('stream_sha256', {})) != set(SPLITS)):
        raise ValueError('Fixed held-out selection changed or has duplicate inputs')
    for row in rows:
        public_row(row, task)
    if conditioned:
        conditioning = packet['conditioning']
        expected_keys = {'protocol', 'conditioning_sha256', 'public_schema_path', 'public_schema_sha256',
                         'source_tool_contract_sha256', 'context_tokens_max'}
        if (set(conditioning) != expected_keys or conditioning['protocol'] != prompting.PROTOCOL
                or conditioning['public_schema_path'] != 'public-contract.json'
                or digest(root / 'public-contract.json') != conditioning['public_schema_sha256']
                or not re.fullmatch('[0-9a-f]{64}', str(conditioning['source_tool_contract_sha256']))
                or type(conditioning['context_tokens_max']) is not int or not 1 <= conditioning['context_tokens_max'] <= 4096):
            raise ValueError('Conditioned public schema asset or declared context cap changed')
        public = read(root / 'public-contract.json')
        prompting.validate_public_contract(task, public)
        if public['conditioning_sha256'] != conditioning['conditioning_sha256']:
            raise ValueError('Conditioning identity differs from the global public schema')
        for row in rows:
            key = 'prompt' if task == 'router' else 'messages'
            if prompting.condition_public_turns(task, row[key], public) != row[key]:
                raise ValueError('A conditioned input lacks its identical global output contract')
    groups = Counter(row['group_id'] for row in rows)
    split_counts = dict(Counter(row['split'] for row in rows))
    if (max(groups.values()) > per_group or any(value > per_group for value in split_counts.values())
            or packet.get('selected_cases') != len(rows) or packet.get('actual_groups') != len(groups)
            or packet.get('split_counts') != split_counts or selected.get('groups') != len(groups)
            or selected.get('split_counts') != split_counts or selected.get('max_rows_per_group') != per_group):
        raise ValueError('Held-out group counts or fixed case allowance changed')
    expected_images = {relative for row in rows for relative in row.get('images', [])}
    if set(packet.get('files', {})) != expected_images:
        raise ValueError('Packet image registry differs from selected inputs')
    for relative, sha in packet['files'].items():
        if not relative.endswith('.png') or digest(environment.safe_file(root, relative)) != sha:
            raise ValueError('Held-out source image changed')
    present = {path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file()}
    public_assets = {'public-contract.json'} if conditioned else set()
    if present != expected_images | {'selected-inputs.json', 'input-packet.json'} | public_assets:
        raise ValueError('Answer-blind packet contains undeclared files')
    return packet, selected


def verify_capsule(task, adapter_root, training_receipt, model_root, environment_lock):
    """Metadata/bytes gate; this function never loads any model or optimizer."""
    adapter_root = Path(adapter_root)
    capsule = read(adapter_root / 'adapter-capsule.json')
    report = read(training_receipt)
    base = environment.verify_model(task, model_root)
    pin = environment.MODELS[task]
    files = capsule.get('files', {})
    if (capsule.get('schema') != 'planproof-peft-adapter-v1' or capsule.get('task') != task
            or capsule.get('base_model_id') != pin['model_id'] or capsule.get('base_revision') != pin['revision']
            or capsule.get('base_model_receipt_sha256') != digest(Path(model_root) / 'model-receipt.json')
            or capsule.get('data_admission', {}).get('manifest_sha256') != DATA_MANIFEST_SHA256
            or capsule.get('data_admission', {}).get('evaluation_source_used') is not False
            or not {'adapter_model.safetensors', 'adapter_config.json'} <= set(files)):
        raise ValueError('Adapter base, corpus, or safetensors capsule identity is invalid')
    for relative, sha in files.items():
        # Trainer exports this exact metadata filename. Hash it as opaque bytes;
        # never deserialize it. PEFT weights must still be safetensors above.
        forbidden = relative.endswith(('.bin', '.py', '.pt', '.pkl')) and relative != 'training_args.bin'
        if forbidden or digest(environment.safe_file(adapter_root, relative)) != sha:
            raise ValueError('Adapter file bytes or executable type changed')
    present = {path.relative_to(adapter_root).as_posix() for path in adapter_root.rglob('*') if path.is_file()}
    if present != set(files) | {'adapter-capsule.json'} or sum(path.stat().st_size for path in adapter_root.rglob('*') if path.is_file()) > 1024**3:
        raise ValueError('Adapter capsule contains undeclared files or exceeds its size cap')
    steps = capsule.get('optimizer_steps')
    initial, final = capsule.get('initial_adapter_values_sha256'), capsule.get('final_adapter_values_sha256')
    if (type(steps) is not int or steps < 1 or capsule.get('adapter_weights_changed') is not True
            or not all(re.fullmatch('[0-9a-f]{64}', str(value)) for value in (initial, final)) or initial == final
            or report.get('global_step') != steps or report.get('adapter_weights_changed') is not True
            or report.get('initial_adapter_values_sha256') != initial or report.get('final_adapter_values_sha256') != final
            or report.get('binding_sha256') != capsule.get('binding_sha256')
            or report.get('adapter_export_sha256') != training.identity(files)
            or report.get('adapter_save_reload_parity') is not True
            or report.get('model_receipt_sha256') != capsule['base_model_receipt_sha256']
            or report.get('environment_lock_sha256') != digest(environment_lock)
            or report.get('data_admission') != capsule.get('data_admission')
            or report.get('task') != task or report.get('status') not in ('completed', 'partial_time_budget', 'failed', 'interrupted')
            or type(report.get('smoke', {}).get('finite_gradient_checks')) is not int
            or report['smoke']['finite_gradient_checks'] < 1):
        raise ValueError('A changed finite-step, save/reloaded exported adapter is required')
    config = read(adapter_root / 'adapter_config.json')
    expected_targets = training.VISION_TARGETS if task == 'vision' else {'q_proj', 'k_proj', 'v_proj', 'o_proj'}
    targets = config.get('target_modules')
    if isinstance(targets, list):
        targets = set(targets)
    if (config.get('peft_type') != 'LORA' or config.get('task_type') != 'CAUSAL_LM' or config.get('r') != 8
            or config.get('lora_alpha') != 16 or config.get('bias') != 'none'
            or config.get('lora_dropout') != 0.05 or targets != expected_targets):
        raise ValueError('Adapter architecture differs from the approved decoder LoRA recipe')
    return {'schema': 'planproof-adapter-eval-admission-v1', 'task': task,
            'capsule_sha256': digest(adapter_root / 'adapter-capsule.json'),
            'training_receipt_sha256': digest(training_receipt), 'environment_lock_sha256': digest(environment_lock),
            'base_model_receipt_sha256': digest(Path(model_root) / 'model-receipt.json'),
            'base_revision': base['revision'], 'data_manifest_sha256': DATA_MANIFEST_SHA256,
            'training_status': report.get('status'), 'optimizer_steps': steps, 'adapter_weights_changed': True,
            'optimizer_state_resume_exercised': report.get('optimizer_state_resume_exercised') is True,
            'finite_gradient_checks_after_resume': report.get('finite_gradient_checks_after_resume', 0),
            'save_reload_parity': True, 'qualified': False}


def native_generation_tokens(processor):
    tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    if type(eos) is not int or eos < 0:
        raise ValueError('Pinned tokenizer requires one nonnegative native EOS token ID')
    if pad is not None and (type(pad) is not int or pad < 0):
        raise ValueError('Pinned tokenizer has an invalid PAD token ID')
    return {'eos_token_id': eos, 'pad_token_id': eos if pad is None else pad}


def align_native_generation_tokens(model, processor):
    """Align generation to the pinned native tokenizer; never rewrite assets."""
    tokens = native_generation_tokens(processor)
    for config in (model.config, getattr(model.config, 'text_config', None), model.generation_config):
        if config is not None:
            for key, value in tokens.items():
                setattr(config, key, value)
    template = getattr(processor, 'chat_template', None)
    if not isinstance(template, str) or not template:
        raise ValueError('Pinned native processor chat template is missing')
    return {**tokens, 'native_chat_template_sha256': hashlib.sha256(template.encode()).hexdigest(),
            'processor_assets_source': 'Pinned verified base processor; no exported training-template substitution',
            'tokenizer_or_processor_assets_modified': False}


def load_model(task, model_root, adapter_root, *, device=0):
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    kwargs = {'local_files_only': True, 'trust_remote_code': False, 'use_safetensors': True,
              'dtype': torch.float16, 'attn_implementation': 'sdpa', 'device_map': {'': device}}
    if task == 'router':
        kwargs['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                          bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        base = AutoModelForCausalLM.from_pretrained(str(model_root), **kwargs)
        # Match the admitted router's FP32 nonquantized base modules; this only
        # freezes/casts parameters and creates no trainer or optimizer.
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
        processor = AutoTokenizer.from_pretrained(str(model_root), local_files_only=True, trust_remote_code=False)
    else:
        base = Qwen3_5ForConditionalGeneration.from_pretrained(str(model_root), **kwargs)
        processor = AutoProcessor.from_pretrained(str(model_root), local_files_only=True, trust_remote_code=False,
                                                 min_pixels=65536, max_pixels=262144)
    model = PeftModel.from_pretrained(base, str(adapter_root), is_trainable=False, local_files_only=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    align_native_generation_tokens(model, processor)
    return model, processor


def generate_one(model, processor, task, row, mode, packet_root, seconds, *, context_tokens_max=None, decoding_contract=None):
    if decoding_contract is not None:
        decoding = validate_v3_decoding_contract(task, decoding_contract)
        case_seconds, max_new_tokens = decoding['case_seconds'], decoding['max_new_tokens']
    else:
        case_seconds, max_new_tokens = CASE_SECONDS, 256 if task == 'router' else 512
    import torch
    from transformers import LogitsProcessor
    class FiniteScores(LogitsProcessor):
        def __call__(self, inputs, scores):
            if bool(torch.isnan(scores).any()) or bool(torch.isposinf(scores).any()) or not bool(torch.isfinite(scores).any()):
                raise RuntimeError('Nonfinite generation logits')
            return scores
    if task == 'router':
        batch = processor.apply_chat_template(row['prompt'], tokenize=True, add_generation_prompt=True,
                                              enable_thinking=False, return_dict=True, return_tensors='pt')
    else:
        from PIL import Image
        from trl.data_utils import prepare_multimodal_messages
        with Image.open(environment.safe_file(packet_root, row['images'][0])) as image:
            messages = prepare_multimodal_messages(row['messages'], images=[image.convert('RGB')])
            batch = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                  enable_thinking=False, return_dict=True, return_tensors='pt')
    input_tokens = int(batch['input_ids'].shape[-1])
    cap = context_tokens_max if context_tokens_max is not None else 1024 if task == 'router' else 1536
    if type(cap) is not int or not 1 <= cap <= 4096:
        raise ValueError('Invalid predeclared source context limit')
    if input_tokens > cap:
        raise ValueError('Source-only held-out prompt exceeds its frozen context cap')
    batch = {key: value.to('cuda:0') for key, value in batch.items()}
    tokenizer = processor.tokenizer if hasattr(processor, 'tokenizer') else processor
    native_tokens = native_generation_tokens(processor)
    context = model.disable_adapter() if mode == 'base' else nullcontext()
    with context, torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        generated = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                   temperature=None, top_p=None, top_k=None, max_time=min(seconds, case_seconds),
                                   use_cache=True, logits_processor=[FiniteScores()], **native_tokens)
    tokens = generated[0, input_tokens:]
    ended = bool(tokens.numel()) and int(tokens[-1]) == native_tokens['eos_token_id']
    return {'status': 'answered' if ended else 'truncated', 'output': tokenizer.decode(tokens, skip_special_tokens=True),
            'input_tokens': input_tokens, 'generated_tokens': int(tokens.numel())}


def predict_pairs(task, packet_root, out, model, processor, *, generate=generate_one):
    packet, selection = verify_packet(packet_root, task)
    limits = evaluation_limits(packet)
    decoding = packet.get('decoding_contract')
    case_seconds = decoding['case_seconds'] if decoding is not None else CASE_SECONDS
    max_new_tokens = decoding['max_new_tokens'] if decoding is not None else 256 if task == 'router' else 512
    generation_budget = limits['generation'] if decoding is not None else limits['generation'] - 5
    out = Path(out)
    dump(out / 'selected-inputs.json', selection)
    started = time.monotonic()
    stopped = False
    rows = []
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_alarm = signal.alarm(0)
    if decoding is not None and previous_alarm:
        # The nested generation allowance cannot extend the helper's remaining
        # whole-job deadline when resource admission/model loading was slow.
        generation_budget = min(generation_budget, max(1, previous_alarm - 1))
    def expired(*unused):
        raise training.ProbeExpired('Owned adapter evaluation generation deadline')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(generation_budget)
    try:
        for item in selection['inputs']:
            for mode in ('base', 'adapter'):
                record = {key: item[key] for key in IDENTITY_KEYS}
                record.update(mode=mode, status='not_run_budget', output='', enable_thinking=False, do_sample=False,
                              max_new_tokens=max_new_tokens)
                if decoding is not None:
                    record.update(case_seconds_max=case_seconds, decoding_contract_sha256=decoding['contract_sha256'])
                before = time.monotonic()
                try:
                    remaining = generation_budget - (before - started)
                    if not stopped and remaining >= 2:
                        kwargs = {'context_tokens_max': packet['conditioning']['context_tokens_max']} if 'conditioning' in packet else {}
                        if decoding is not None:
                            kwargs['decoding_contract'] = decoding
                        record.update(generate(model, processor, task, item, mode, packet_root, min(remaining - 1, case_seconds), **kwargs))
                except training.ProbeExpired:
                    stopped = True
                    record.update(status='timed_out', error_type='ProbeExpired')
                except Exception as exc:
                    record.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1000])
                    if type(exc).__name__ in ('OutOfMemoryError', 'CudaError') or 'Nonfinite generation logits' in str(exc):
                        stopped = True
                finally:
                    record['elapsed_seconds'] = time.monotonic() - before
                    rows.append(record)
    except training.ProbeExpired:
        stopped = True
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_alarm:
            signal.alarm(max(1, previous_alarm - math.ceil(time.monotonic() - started)))
    seen = {(row['id'], row['mode']) for row in rows}
    for item in selection['inputs']:
        for mode in ('base', 'adapter'):
            if (item['id'], mode) not in seen:
                missing = {**{key: item[key] for key in IDENTITY_KEYS}, 'mode': mode, 'status': 'not_run_budget',
                             'output': '', 'elapsed_seconds': 0, 'enable_thinking': False, 'do_sample': False,
                             'max_new_tokens': max_new_tokens}
                if decoding is not None:
                    missing.update(case_seconds_max=case_seconds, decoding_contract_sha256=decoding['contract_sha256'])
                rows.append(missing)
    closure = training.close_probe_predictions(out / 'predictions.jsonl', out / 'selected-inputs.json', rows)
    evaluation_closure = {'schema': 'planproof-adapter-eval-closure-v1',
         'input_packet_sha256': digest(Path(packet_root) / 'input-packet.json'),
         'admission_sha256': digest(out / 'adapter-admission.json'),
         'prediction_closure_sha256': digest(out / 'predictions-closed.json'),
         'attempts': len(rows), 'selected_cases': packet['selected_cases'], 'all_attempts_retained': True,
         'oracle_opened': False, 'qualified': False}
    if decoding is not None:
        evaluation_closure['decoding_contract'] = decoding
        evaluation_closure['generation_seconds_available'] = generation_budget
    dump(out / 'evaluation-closed.json', evaluation_closure)
    return closure


def score_closed(task, data_root, manifest_path, packet_root, out):
    pinned_manifest(manifest_path)
    packet, selection = verify_packet(packet_root, task)
    out = Path(out)
    closed = read(out / 'evaluation-closed.json')
    if (closed.get('schema') != 'planproof-adapter-eval-closure-v1' or closed.get('oracle_opened') is not False
            or closed.get('input_packet_sha256') != digest(Path(packet_root) / 'input-packet.json')
            or closed.get('admission_sha256') != digest(out / 'adapter-admission.json')
            or closed.get('prediction_closure_sha256') != digest(out / 'predictions-closed.json')
            or read(out / 'selected-inputs.json') != selection):
        raise ValueError('Evaluation closure, input packet, or adapter admission changed')
    if 'decoding_contract' in packet and closed.get('decoding_contract') != packet['decoding_contract']:
        raise ValueError('Closed decoding limits differ from the predeclared V3 packet')
    predictions_closed = read(out / 'predictions-closed.json')
    if (predictions_closed.get('schema') != 'planproof-adapter-probe-closure-v1'
            or predictions_closed.get('predictions_sha256') != digest(out / 'predictions.jsonl')
            or predictions_closed.get('selection_sha256') != digest(out / 'selected-inputs.json')):
        raise ValueError('Prediction bytes changed after closure')
    extended = packet['schema'] == 'planproof-adapter-eval-input-v3'
    _, declared = (select_diagnostic_inputs(task, data_root, manifest_path) if extended else
                   training.select_probe_inputs(task, data_root, manifest_path))
    if not extended:
        declared['scope'] = 'Predeclared owned component development probe; no independent qualification'
    if 'conditioning' in packet:
        manifest = read(manifest_path)
        contract_path = environment.safe_file(data_root, manifest['tool_contract_path'])
        if (digest(contract_path) != manifest['files'].get(manifest['tool_contract_path'])
                or digest(contract_path) != packet['conditioning']['source_tool_contract_sha256']):
            raise ValueError('Conditioned source global schema differs from the frozen corpus')
        public = prompting.public_conditioning_contract(task, read(contract_path))
        if public != read(Path(packet_root) / 'public-contract.json'):
            raise ValueError('Public output contract differs from its original global schema')
        for row in declared['inputs']:
            key = 'prompt' if task == 'router' else 'messages'
            row[key] = prompting.condition_public_turns(task, row[key], public)
    if declared != selection:
        raise ValueError('Closed inputs differ from the original fixed held-out selector')
    rows = [json.loads(line) for line in (out / 'predictions.jsonl').read_text().splitlines()]
    expected = {(item['id'], mode): item for item in selection['inputs'] for mode in ('base', 'adapter')}
    if len(rows) != len(expected) or {(row['id'], row['mode']) for row in rows} != set(expected):
        raise ValueError('Matched attempts were dropped or duplicated')
    for row in rows:
        if row.get('status') not in STATUSES or any(row.get(key) != expected[row['id'], row['mode']][key] for key in IDENTITY_KEYS):
            raise ValueError('Prediction source or split identity changed')
    # This is the first operation that accesses held-out target values.
    scores = training.grade_closed_probe(task, data_root, manifest_path, out)
    scores.update(adapter_admission=read(out / 'adapter-admission.json'),
                  actual_groups=packet['actual_groups'], paired_cases=packet['selected_cases'],
                  selection_deficit=packet['requested_cases'] - packet['selected_cases'], end_to_end_accuracy=None, qualified=False)
    if 'conditioning' in packet:
        scores.update(prompt_protocol=prompting.PROTOCOL, conditioning_sha256=packet['conditioning']['conditioning_sha256'],
                      comparison_scope='Same existing adapters, same fixed cases, new global-schema prompt protocol; not a training-effect comparison')
    if extended:
        scores.update(packet_protocol=packet['schema'], selection_policy_sha256=DIAGNOSTIC_POLICY_SHA256,
                      decoding_contract=packet['decoding_contract'],
                      coverage=selection['coverage'], coverage_deficits=selection['selection_deficits'],
                      tiny_two_family_probe=True,
                      comparison_scope='Balanced public-ID component diagnostic within two source families; no independent qualification or checkpoint selection')
    dump(out / 'scores.json', scores)
    return scores


def main(argv=None):
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare-inputs', 'predict', 'score'))
    parser.add_argument('--task', choices=('router', 'vision'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--packet-root', type=Path)
    parser.add_argument('--packet-sha256', help='CPU-prepared immutable input-packet.json SHA256; required for prediction/scoring')
    parser.add_argument('--model-root', type=Path)
    parser.add_argument('--adapter-root', type=Path)
    parser.add_argument('--training-receipt', type=Path)
    parser.add_argument('--environment-lock', type=Path)
    parser.add_argument('--schema-conditioned', action='store_true', help='Prepare explicit V2 global-schema-conditioned inputs; preserve raw V1 by default')
    parser.add_argument('--context-tokens', type=int, help='Explicit V2 context limit after source-only CPU token admission; never truncate')
    parser.add_argument('--diagnostic-rows', type=int, choices=(4, 16), default=4,
                        help='Explicit V3 balanced 16-case diagnostic; default V1/V2 fixed four cases remains unchanged')
    args = parser.parse_args(argv)
    remote_guard()
    if args.stage != 'prepare-inputs' and (args.schema_conditioned or args.context_tokens is not None or args.diagnostic_rows != 4):
        parser.error('Conditioning and context options belong only to explicit V2 input preparation')
    if Path('/kaggle/working').resolve() not in args.out.resolve().parents:
        raise ValueError('Outputs must stay in private remote working storage')
    if args.stage in ('prepare-inputs', 'score') and (args.data_root is None or args.manifest is None):
        parser.error('Input preparation and closed scoring require --data-root and --manifest')
    if args.stage == 'prepare-inputs':
        prepare_packet(args.task, args.data_root, args.manifest, args.out,
                       schema_conditioned=args.schema_conditioned, context_tokens=args.context_tokens, diagnostic_rows=args.diagnostic_rows)
    elif args.stage == 'score':
        if args.packet_root is None or args.packet_sha256 is None:
            parser.error('Scoring requires the closed input packet')
        if digest(args.packet_root / 'input-packet.json') != args.packet_sha256:
            raise ValueError('Input packet differs from the predeclared CPU receipt')
        score_closed(args.task, args.data_root, args.manifest, args.packet_root, args.out)
    else:
        if any(getattr(args, key) is None for key in ('packet_root', 'packet_sha256', 'model_root', 'adapter_root', 'training_receipt', 'environment_lock')):
            parser.error('Prediction requires packet, base, adapter, training receipt and environment lock')
        if args.data_root is not None or args.manifest is not None:
            parser.error('Prediction cannot accept original target data paths')
        if digest(args.packet_root / 'input-packet.json') != args.packet_sha256:
            raise ValueError('Input packet differs from the predeclared CPU receipt')
        packet, _ = verify_packet(args.packet_root, args.task)
        limits = evaluation_limits(packet)
        environment.verify_environment(args.environment_lock)
        admission = verify_capsule(args.task, args.adapter_root, args.training_receipt, args.model_root, args.environment_lock)
        args.out.mkdir(parents=True, exist_ok=False)
        dump(args.out / 'adapter-admission.json', admission)
        training.offline_boundary()
        receipt = {'schema': 'planproof-adapter-eval-job-v1', 'task': args.task, 'status': 'loading',
                   'source_sha256': digest(__file__), 'admission_sha256': digest(args.out / 'adapter-admission.json'),
                   'qualified': False, 'training_performed': False, 'paid_spend_eur': 0,
                   'models_downloaded': False, 'generation_seconds_max': limits['generation'],
                   'whole_seconds_max': limits['whole'], 'models_loaded': False,
                   'budget_scope': 'Helper entry including metadata/hash admission; excludes upstream interpreter and wheel setup'}
        if 'decoding_contract' in packet:
            receipt['decoding_contract'] = packet['decoding_contract']
        dump(args.out / 'receipt.json', receipt)
        previous_handler = signal.getsignal(signal.SIGALRM)
        def expired(*unused):
            raise TimeoutError('Adapter evaluation reached its whole-job deadline')
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(max(1, math.floor(limits['whole'] - (time.monotonic() - started))))
        try:
            receipt['allocated_devices'] = training.allocated_devices()
            model, processor = load_model(args.task, args.model_root, args.adapter_root)
            receipt['models_loaded'] = True
            receipt['native_generation_contract'] = align_native_generation_tokens(model, processor)
            predict_pairs(args.task, args.packet_root, args.out, model, processor)
            receipt.update(status='predictions_closed_pending_separate_score',
                           evaluation_closure_sha256=digest(args.out / 'evaluation-closed.json'))
        except BaseException as exc:
            receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:1000])
            raise
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous_handler)
            receipt.update(elapsed_wall_seconds=time.monotonic() - started,
                           observed_allocated_device_seconds=(time.monotonic() - started) * 2)
            dump(args.out / 'receipt.json', receipt)


if __name__ == '__main__':
    main()
