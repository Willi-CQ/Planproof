"""Remote CPU fixtures only: no model load, optimizer, inference or rendering."""
import json
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
import sys

import pytest

from tools import free_agent_adapter_evaluate_remote as evaluate


TARGET = {'operation': 'count', 'scope': 'ORACLE_VALUE_NEVER_IN_PACKET', 'steps': [],
          'escalation': 'none', 'quantity_basis': 'generic'}


@pytest.mark.parametrize('eos,pad', [(None, 0), (True, 0), (-1, 0), ([2, 3], 0), (2, True), (2, -1)])
def test_native_generation_refuses_missing_ambiguous_or_noninteger_token_ids(eos, pad):
    with pytest.raises(ValueError):
        evaluate.native_generation_tokens(SimpleNamespace(eos_token_id=eos, pad_token_id=pad))


@pytest.mark.parametrize('last_token,expected_status', [(248046, 'answered'), (7, 'truncated')])
def test_actual_generation_call_uses_native_eos_despite_mismatched_base_config_without_mutating_processor(
        tmp_path, monkeypatch, last_token, expected_status):
    """Exercise generate_one's real call wiring with explicitly fake tensors.

    No Torch/Transformers model or CUDA operation is loaded. The fake generator
    checks the actual kwargs; the terminal-token assertion remains strict.
    """
    asset = tmp_path / 'chat_template.jinja'
    asset.write_text('native pinned template fixture', encoding='utf-8')
    original_asset_sha = evaluate.digest(asset)
    calls = []
    class Inputs:
        shape = (1, 3)
        def to(self, device):
            assert device == 'cuda:0'
            return self
    class Tokens:
        def numel(self):
            return 2
        def __getitem__(self, key):
            assert key == -1
            return last_token
    class Generated:
        def __getitem__(self, key):
            assert key[0] == 0 and key[1].start == 3
            return Tokens()
    class Processor:
        eos_token_id = 248046
        pad_token_id = None
        chat_template = asset.read_text()
        def apply_chat_template(self, turns, **kwargs):
            calls.append(('template', turns, kwargs))
            assert kwargs == {'tokenize': True, 'add_generation_prompt': True, 'enable_thinking': False,
                              'return_dict': True, 'return_tensors': 'pt'}
            return {'input_ids': Inputs(), 'attention_mask': Inputs()}
        def decode(self, tokens, **kwargs):
            assert kwargs == {'skip_special_tokens': True}
            return 'native output; no oracle value'
        def save_pretrained(self, *args, **kwargs):
            pytest.fail('Generation must not save or rewrite processor assets')
    class Model:
        config = SimpleNamespace(eos_token_id=7, pad_token_id=8, text_config=SimpleNamespace(eos_token_id=9))
        generation_config = SimpleNamespace(eos_token_id=7, pad_token_id=8)
        def disable_adapter(self):
            return nullcontext()
        def generate(self, **kwargs):
            calls.append(('generate', kwargs))
            assert kwargs['eos_token_id'] == 248046 and kwargs['pad_token_id'] == 248046
            assert kwargs['do_sample'] is False and kwargs['max_time'] == 14
            return Generated()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext,
                        autocast=lambda *args, **kwargs: nullcontext(), float16='synthetic-fp16'))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(LogitsProcessor=object))
    model, processor = Model(), Processor()
    row = {'prompt': [{'role': 'user', 'content': 'Read the provided source.'}]}
    # generate_one must override EOS on the call even if the caller did not
    # normalize the base generation_config beforehand.
    result = evaluate.generate_one(model, processor, 'router', row, 'base', tmp_path, 14)
    assert result['status'] == expected_status
    assert model.generation_config.eos_token_id == 7
    audit = evaluate.align_native_generation_tokens(model, processor)
    assert model.generation_config.eos_token_id == model.config.eos_token_id == model.config.text_config.eos_token_id == 248046
    assert audit['tokenizer_or_processor_assets_modified'] is False
    assert processor.pad_token_id is None and processor.eos_token_id == 248046
    assert processor.chat_template == asset.read_text() and evaluate.digest(asset) == original_asset_sha
    assert calls[0][1] is row['prompt']


@pytest.mark.parametrize('task', ['router', 'vision'])
@pytest.mark.parametrize('protocol', ['v1', 'v2', 'v3'])
def test_actual_generate_wiring_preserves_legacy_limits_and_matches_v3_generous_limits(tmp_path, monkeypatch, task, protocol):
    """Call production generate_one with fake runtime objects; never run a model."""
    from PIL import Image
    class Input:
        shape = (1, 3)
        def to(self, device):
            return self
    class Tokens:
        def numel(self):
            return 2
        def __getitem__(self, key):
            return 248046
    class Generated:
        def __getitem__(self, key):
            return Tokens()
    class Processor:
        eos_token_id, pad_token_id = 248046, 0
        def apply_chat_template(self, turns, **kwargs):
            assert kwargs['enable_thinking'] is False
            return {'input_ids': Input()}
        def decode(self, tokens, **kwargs):
            return ' 007.04 \r\n'
    calls = []
    class Model:
        def disable_adapter(self):
            return nullcontext()
        def generate(self, **kwargs):
            calls.append(kwargs)
            return Generated()
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext,
                        autocast=lambda *args, **kwargs: nullcontext(), float16='fake-fp16'))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(LogitsProcessor=object))
    trl, trl_data = ModuleType('trl'), ModuleType('trl.data_utils')
    trl.__path__ = []
    trl_data.prepare_multimodal_messages = lambda turns, images: turns
    trl.data_utils = trl_data
    monkeypatch.setitem(sys.modules, 'trl', trl)
    monkeypatch.setitem(sys.modules, 'trl.data_utils', trl_data)
    monkeypatch.setattr(Image, 'open', lambda path: nullcontext(SimpleNamespace(convert=lambda mode: object())))
    (tmp_path / 'source.png').write_bytes(b'Explicit fake image path; never decode or render.')
    row = {'prompt': [{'role': 'user', 'content': 'Read source.'}],
           'messages': [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'Read source.'}]}],
           'images': ['source.png']}
    kwargs = {'context_tokens_max': 2048} if protocol != 'v1' else {}
    if protocol == 'v3':
        kwargs['decoding_contract'] = evaluate.v3_decoding_contract(task)
    expected_seconds = 30 if protocol == 'v3' else 14
    expected_tokens = 512 if protocol == 'v3' or task == 'vision' else 256
    for mode in ('base', 'adapter'):
        result = evaluate.generate_one(Model(), Processor(), task, row, mode, tmp_path, 60, **kwargs)
        assert result['status'] == 'answered' and result['output'] == ' 007.04 \r\n'
    assert len(calls) == 2
    assert all(call['max_time'] == expected_seconds and call['max_new_tokens'] == expected_tokens for call in calls)
    assert all(call['do_sample'] is False and call['eos_token_id'] == 248046 for call in calls)


def owned_fixture(tmp_path, monkeypatch, task='router'):
    root = tmp_path / 'owned'
    root.mkdir()
    files = {}
    for index, split in enumerate(evaluate.SPLITS):
        rows = []
        for case in range(2):
            row = {'id': f'family-{index}-visual-{case}', 'group_id': f'group-{index}',
                   'scene_family': f'family-{index}', 'split': split, 'language': 'en',
                   'provenance': {'source_sha256': 'a' * 64}, 'target': TARGET,
                   'prompt': [{'role': 'user', 'content': 'Read only the provided source.'}]}
            if task == 'vision':
                relative = f'images/{index}-{case}.png'
                image = root / relative
                image.parent.mkdir(exist_ok=True)
                image.write_bytes(b'Explicit fake PNG fixture; no rendering or image loading.')
                files[relative] = evaluate.digest(image)
                row.update(images=[relative], messages=[{'role': 'user', 'content': [
                    {'type': 'image'}, {'type': 'text', 'text': 'Read visible source.'}]},
                    {'role': 'assistant', 'content': json.dumps({'secret_gold': True})}])
            rows.append(row)
        relative = f'{task}/{split}.jsonl'
        path = root / relative
        path.parent.mkdir(exist_ok=True)
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        files[relative] = evaluate.digest(path)
    contract = {'tools': {}, 'router_target_schema': {'type': 'object', 'required': list(TARGET),
                 'properties': {key: {'type': 'array' if key == 'steps' else 'string'} for key in TARGET},
                 'additionalProperties': False},
                'vision_target_schema': {'oneOf': [{'type': 'object', 'properties': {'kind': {'const': 'source_observation'}}},
                                                 {'type': 'object', 'properties': {'kind': {'const': 'local_inventory'}}}]}}
    evaluate.dump(root / 'tool-contract.json', contract)
    files['tool-contract.json'] = evaluate.digest(root / 'tool-contract.json')
    manifest = root / 'manifest.json'
    evaluate.dump(manifest, {'schema': 'planproof-owned-data-v1', 'files': files, 'tool_contract_path': 'tool-contract.json'})
    monkeypatch.setattr(evaluate, 'DATA_MANIFEST_SHA256', evaluate.digest(manifest))
    packet = tmp_path / 'packet'
    evaluate.prepare_packet(task, root, manifest, packet)
    return root, manifest, packet


def diagnostic_fixture(tmp_path, monkeypatch, task='router', missing_labels=False):
    root, manifest_path, old_packet = owned_fixture(tmp_path, monkeypatch, task)
    manifest = evaluate.read(manifest_path)
    for group_index, split in enumerate(evaluate.SPLITS):
        rows = []
        slots = ([f'q{index}' for index in range(8)] if task == 'router' else
                 [f'visual-{index:02d}' for index in range(8) if not missing_labels or index % 4 != 1]
                 + ['inventory-0-window', 'inventory-0-toilet', 'inventory-1-door', 'inventory-1-toilet'])
        for index, slot in enumerate(slots):
            language = ('en' if int(slot[1:]) % 2 == 0 else 'de') if task == 'router' else (
                ('en' if int(slot[-2:]) % 2 == 0 else 'de') if slot.startswith('visual') else
                'en' if '-0-' in slot else 'de')
            row = {'id': f'family-{group_index}-v0000-{slot}', 'group_id': f'group-{group_index}',
                   'scene_family': f'family-{group_index}', 'split': split, 'language': language,
                   'provenance': {'source_sha256': 'a' * 64}, 'target': TARGET,
                   'prompt': [{'role': 'user', 'content': f'Public request class {slot}.'}]}
            if task == 'vision':
                relative = f'diagnostic/{group_index}-{index}.png'
                image = root / relative
                image.parent.mkdir(exist_ok=True)
                image.write_bytes(b'Fake owned PNG fixture; never decoded.')
                manifest['files'][relative] = evaluate.digest(image)
                row.update(images=[relative], messages=[{'role': 'user', 'content': [
                    {'type': 'image'}, {'type': 'text', 'text': f'Public request class {slot}.'}]},
                    {'role': 'assistant', 'content': 'DO_NOT_COPY_HIDDEN_TARGET'}])
            rows.append(row)
        relative = f'{task}/{split}.jsonl'
        path = root / relative
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        manifest['files'][relative] = evaluate.digest(path)
    evaluate.dump(manifest_path, manifest)
    monkeypatch.setattr(evaluate, 'DATA_MANIFEST_SHA256', evaluate.digest(manifest_path))
    return root, manifest_path, old_packet


def capsule_fixture(tmp_path, monkeypatch):
    model = tmp_path / 'base'
    model.mkdir()
    evaluate.dump(model / 'model-receipt.json', {'revision': evaluate.environment.MODELS['router']['revision'],
                                               'synthetic_fixture_only': True})
    monkeypatch.setattr(evaluate.environment, 'verify_model', lambda task, root: evaluate.read(model / 'model-receipt.json'))
    lock = tmp_path / 'environment-lock.json'
    evaluate.dump(lock, {'synthetic_fixture_only': True})
    adapter = tmp_path / 'adapter'
    adapter.mkdir()
    (adapter / 'adapter_model.safetensors').write_bytes(b'FAKE adapter bytes; never load this fixture.')
    (adapter / 'training_args.bin').write_bytes(b'OPAQUE Trainer metadata fixture; intentionally not a loadable pickle.')
    evaluate.dump(adapter / 'adapter_config.json', {'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'r': 8,
                 'lora_alpha': 16, 'bias': 'none', 'lora_dropout': 0.05,
                 'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']})
    files = {path.name: evaluate.digest(path) for path in adapter.iterdir()}
    data = {'manifest_sha256': evaluate.DATA_MANIFEST_SHA256, 'evaluation_source_used': False}
    capsule = {'schema': 'planproof-peft-adapter-v1', 'task': 'router',
               'base_model_id': evaluate.environment.MODELS['router']['model_id'],
               'base_revision': evaluate.environment.MODELS['router']['revision'],
               'base_model_receipt_sha256': evaluate.digest(model / 'model-receipt.json'),
               'binding_sha256': 'c' * 64, 'data_admission': data, 'files': files,
               'optimizer_steps': 2, 'adapter_weights_changed': True,
               'initial_adapter_values_sha256': 'a' * 64, 'final_adapter_values_sha256': 'b' * 64}
    evaluate.dump(adapter / 'adapter-capsule.json', capsule)
    receipt = tmp_path / 'training-receipt.json'
    evaluate.dump(receipt, {'task': 'router', 'status': 'partial_time_budget', 'global_step': 2, 'adapter_weights_changed': True,
                 'initial_adapter_values_sha256': 'a' * 64, 'final_adapter_values_sha256': 'b' * 64,
                 'binding_sha256': 'c' * 64, 'adapter_export_sha256': evaluate.training.identity(files),
                 'adapter_save_reload_parity': True, 'model_receipt_sha256': capsule['base_model_receipt_sha256'],
                 'environment_lock_sha256': evaluate.digest(lock), 'data_admission': data,
                 'smoke': {'finite_gradient_checks': 1}, 'optimizer_state_resume_exercised': False})
    return adapter, receipt, model, lock


@pytest.mark.parametrize('task', ['router', 'vision'])
def test_packet_is_fixed_four_inputs_two_groups_and_contains_no_targets_or_assistants(tmp_path, monkeypatch, task):
    _, _, packet_root = owned_fixture(tmp_path, monkeypatch, task)
    packet, selected = evaluate.verify_packet(packet_root, task)
    assert packet['selected_cases'] == 4 and packet['actual_groups'] == 2
    assert packet['split_counts'] == {split: 2 for split in evaluate.SPLITS}
    assert all(row['split'] != 'train' for row in selected['inputs'])
    assert 'ORACLE_VALUE_NEVER_IN_PACKET' not in (packet_root / 'selected-inputs.json').read_text()
    assert 'secret_gold' not in (packet_root / 'selected-inputs.json').read_text()
    assert not any(turn['role'] == 'assistant' for row in selected['inputs'] for turn in row.get('prompt', row.get('messages', [])))
    assert set(packet['files']) == {name for row in selected['inputs'] for name in row.get('images', [])}


@pytest.mark.parametrize('task', ['router', 'vision'])
def test_v2_conditioning_keeps_raw_packets_and_fixed_case_selection_immutable(tmp_path, monkeypatch, task):
    root, manifest, raw = owned_fixture(tmp_path, monkeypatch, task)
    raw_sha = evaluate.digest(raw / 'input-packet.json')
    raw_selection_sha = evaluate.digest(raw / 'selected-inputs.json')
    old_packet, old_inputs = evaluate.verify_packet(raw, task)
    conditioned = tmp_path / 'conditioned'
    evaluate.prepare_packet(task, root, manifest, conditioned, schema_conditioned=True, context_tokens=2048)
    packet, selected = evaluate.verify_packet(conditioned, task)
    assert packet['schema'] == 'planproof-adapter-eval-input-v2'
    assert packet['conditioning']['context_tokens_max'] == 2048
    assert packet['files'] == old_packet['files']
    assert [row['id'] for row in selected['inputs']] == [row['id'] for row in old_inputs['inputs']]
    assert packet['actual_groups'] == 2 and packet['selected_cases'] == 4
    assert evaluate.digest(raw / 'input-packet.json') == raw_sha
    assert evaluate.digest(raw / 'selected-inputs.json') == raw_selection_sha
    assert 'ORACLE_VALUE_NEVER_IN_PACKET' not in (conditioned / 'selected-inputs.json').read_text()
    public = evaluate.read(conditioned / 'public-contract.json')
    assert packet['conditioning']['conditioning_sha256'] == public['conditioning_sha256']
    key = 'prompt' if task == 'router' else 'messages'
    assert all(public['conditioning_sha256'] in row[key][0]['content'] for row in selected['inputs'])


def test_v2_packet_refuses_schema_asset_tampering_and_missing_conditioning(tmp_path, monkeypatch):
    root, manifest, _ = owned_fixture(tmp_path, monkeypatch)
    packet_root = tmp_path / 'conditioned'
    evaluate.prepare_packet('router', root, manifest, packet_root, schema_conditioned=True)
    (packet_root / 'public-contract.json').write_text('{}')
    with pytest.raises(ValueError):
        evaluate.verify_packet(packet_root, 'router')


def test_v2_public_conditioning_is_independent_of_perturbed_actual_projection_targets(tmp_path, monkeypatch):
    root, manifest_path, _ = owned_fixture(tmp_path, monkeypatch)
    first = tmp_path / 'first-conditioned'
    evaluate.prepare_packet('router', root, manifest_path, first, schema_conditioned=True)
    manifest = evaluate.read(manifest_path)
    for split in evaluate.SPLITS:
        relative = f'router/{split}.jsonl'
        path = root / relative
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row['target'] = {'secret_answer': 'PERTURBED_ORACLE_NEVER_TRANSMITTED'}
            row['completion'] = [{'role': 'assistant', 'content': 'PERTURBED_ASSISTANT_NEVER_TRANSMITTED'}]
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        manifest['files'][relative] = evaluate.digest(path)
    evaluate.dump(manifest_path, manifest)
    monkeypatch.setattr(evaluate, 'DATA_MANIFEST_SHA256', evaluate.digest(manifest_path))
    second = tmp_path / 'second-conditioned'
    evaluate.prepare_packet('router', root, manifest_path, second, schema_conditioned=True)
    assert evaluate.read(first / 'public-contract.json') == evaluate.read(second / 'public-contract.json')
    left = evaluate.read(first / 'selected-inputs.json')['inputs']
    right = evaluate.read(second / 'selected-inputs.json')['inputs']
    assert left == right
    assert 'PERTURBED_ORACLE' not in (second / 'selected-inputs.json').read_text()
    assert 'PERTURBED_ASSISTANT' not in (second / 'selected-inputs.json').read_text()


def test_v3_router_balances_all_eight_public_requests_without_changing_v1_or_v2(tmp_path, monkeypatch):
    root, manifest, _ = diagnostic_fixture(tmp_path, monkeypatch)
    raw, conditioned, broad = (tmp_path / name for name in ('raw-new', 'conditioned-new', 'broad'))
    evaluate.prepare_packet('router', root, manifest, raw)
    evaluate.prepare_packet('router', root, manifest, conditioned, schema_conditioned=True)
    frozen = {path.name: (evaluate.digest(path / 'input-packet.json'), evaluate.digest(path / 'selected-inputs.json')) for path in (raw, conditioned)}
    evaluate.prepare_packet('router', root, manifest, broad, schema_conditioned=True, diagnostic_rows=16)
    packet, selected = evaluate.verify_packet(broad, 'router')
    assert packet['requested_cases'] == packet['selected_cases'] == 16 and packet['actual_groups'] == 2
    assert selected['split_counts'] == {split: 8 for split in evaluate.SPLITS}
    assert len(selected['coverage']['public_classes']) == 8
    assert selected['coverage']['languages'] == {'en': 8, 'de': 8}
    assert selected['coverage']['distinct_source_images'] == 1  # honest shared synthetic source fixture
    assert selected['selection_deficits'] == []
    assert evaluate.evaluation_limits(packet) == {'generation': 960, 'whole': 1200}
    for path in (raw, conditioned):
        assert (evaluate.digest(path / 'input-packet.json'), evaluate.digest(path / 'selected-inputs.json')) == frozen[path.name]
        assert evaluate.evaluation_limits(evaluate.read(path / 'input-packet.json')) == {'generation': 120, 'whole': 570}
    with pytest.raises(ValueError):
        evaluate.prepare_packet('router', root, manifest, tmp_path / 'raw-16-forbidden', diagnostic_rows=16)


def test_v3_visual_missing_public_label_classes_are_reported_not_fabricated(tmp_path, monkeypatch):
    root, manifest, _ = diagnostic_fixture(tmp_path, monkeypatch, 'vision', missing_labels=True)
    packet_root = tmp_path / 'broad'
    evaluate.prepare_packet('vision', root, manifest, packet_root, schema_conditioned=True, diagnostic_rows=16)
    packet, selected = evaluate.verify_packet(packet_root, 'vision')
    assert packet['selected_cases'] == 16 and len({row['id'] for row in selected['inputs']}) == 16
    assert selected['coverage']['languages'] == {'en': 8, 'de': 8}
    assert 'visual_label' not in selected['coverage']['public_classes']
    assert len(selected['selection_deficits']) == 2
    assert all(row['requested_class'] == 'visual_label' for row in selected['selection_deficits'])
    assert 'DO_NOT_COPY_HIDDEN_TARGET' not in (packet_root / 'selected-inputs.json').read_text()


@pytest.mark.parametrize('source_id,slot,kind', [
    ('owned-family-08-courtyard-v0000-visual-04', 'visual-04', 'visual_number'),
    ('owned-family-09-cross-v0000-visual-02', 'visual-02', 'visual_area'),
    ('owned-family-08-courtyard-v0000-visual-00', 'visual-00', 'visual_number'),
    ('owned-family-08-courtyard-v0000-visual-01', 'visual-01', 'visual_label'),
    ('owned-family-09-cross-v0000-visual-07', 'visual-07', 'visual_symbol'),
    ('legacy-owned-v0000-visual-4', 'visual-04', 'visual_number'),
])
def test_v3_visual_descriptor_accepts_actual_zero_padded_owned_source_ids(source_id, slot, kind):
    assert evaluate.diagnostic_descriptor('vision', {'id': source_id}) == {'slot': slot, 'class': kind}


@pytest.mark.parametrize('suffix', ['08', '008', '004', '99', '-1', '04-extra'])
def test_v3_visual_descriptor_refuses_out_of_range_or_ambiguous_source_indices(suffix):
    assert evaluate.diagnostic_descriptor('vision', {'id': 'owned-family-08-courtyard-v0000-visual-' + suffix}) is None


def test_v3_balanced_public_selection_does_not_depend_on_projection_answers(tmp_path, monkeypatch):
    root, manifest_path, _ = diagnostic_fixture(tmp_path, monkeypatch)
    first, selected = evaluate.select_diagnostic_inputs('router', root, manifest_path)
    manifest = evaluate.read(manifest_path)
    for split in evaluate.SPLITS:
        relative = f'router/{split}.jsonl'
        path = root / relative
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for row in rows:
            row['target'] = {'DO_NOT_USE_ORACLE': row['id'][::-1]}
            row['completion'] = [{'role': 'assistant', 'content': 'PRIVATE TARGET VALUE'}]
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        manifest['files'][relative] = evaluate.digest(path)
    evaluate.dump(manifest_path, manifest)
    monkeypatch.setattr(evaluate, 'DATA_MANIFEST_SHA256', evaluate.digest(manifest_path))
    second, changed = evaluate.select_diagnostic_inputs('router', root, manifest_path)
    assert first == second and selected['slot_assignments'] == changed['slot_assignments']
    assert selected['coverage'] == changed['coverage'] and selected['selection_deficits'] == changed['selection_deficits']


def test_v3_all_32_matched_predictions_close_before_unchanged_strict_grading(tmp_path, monkeypatch):
    root, manifest, _ = diagnostic_fixture(tmp_path, monkeypatch)
    packet = tmp_path / 'broad'
    evaluate.prepare_packet('router', root, manifest, packet, schema_conditioned=True, diagnostic_rows=16)
    out = tmp_path / 'broad-predictions'
    out.mkdir()
    evaluate.dump(out / 'adapter-admission.json', {'synthetic_fixture_only': True})
    calls = []
    def generate(model, processor, task, row, mode, packet_root, seconds, **kwargs):
        assert not (out / 'scores.json').exists()
        assert seconds == 30 and kwargs['decoding_contract']['max_new_tokens'] == 512
        calls.append((row['id'], mode))
        return {'status': 'answered', 'output': json.dumps(TARGET)}
    evaluate.predict_pairs('router', packet, out, object(), object(), generate=generate)
    assert len(calls) == len(set(calls)) == 32
    assert evaluate.read(out / 'evaluation-closed.json')['oracle_opened'] is False
    scores = evaluate.score_closed('router', root, manifest, packet, out)
    assert scores['aggregate']['base']['attempts'] == scores['aggregate']['adapter']['attempts'] == 16
    assert scores['aggregate']['base']['exact_targets'] == scores['aggregate']['adapter']['exact_targets'] == 16
    assert scores['selection_deficit'] == 0 and scores['actual_groups'] == 2 and scores['qualified'] is False
    assert scores['end_to_end_accuracy'] is None and 'checkpoint selection' in scores['comparison_scope']


@pytest.mark.parametrize('field,value', [('case_seconds', 14), ('max_new_tokens', 256), ('source_sha256', '0' * 64)])
def test_v3_packet_refuses_self_consistent_but_changed_decoding_limits_or_source(tmp_path, monkeypatch, field, value):
    root, manifest, _ = diagnostic_fixture(tmp_path, monkeypatch)
    packet_root = tmp_path / 'broad'
    evaluate.prepare_packet('router', root, manifest, packet_root, schema_conditioned=True, diagnostic_rows=16)
    packet = evaluate.read(packet_root / 'input-packet.json')
    contract = packet['decoding_contract']
    assert contract['source_sha256'] == evaluate.digest(evaluate.__file__)
    contract[field] = value
    contract['contract_sha256'] = evaluate.prompting.sha256({key: item for key, item in contract.items() if key != 'contract_sha256'})
    evaluate.dump(packet_root / 'input-packet.json', packet)
    with pytest.raises(ValueError, match='decoding limits/source'):
        evaluate.verify_packet(packet_root, 'router')


def test_v3_genuine_failure_retains_all_pairs_and_cannot_extend_whole_deadline(tmp_path, monkeypatch):
    root, manifest, _ = diagnostic_fixture(tmp_path, monkeypatch)
    packet = tmp_path / 'broad'
    evaluate.prepare_packet('router', root, manifest, packet, schema_conditioned=True, diagnostic_rows=16)
    out = tmp_path / 'failed-pairs'
    out.mkdir()
    evaluate.dump(out / 'adapter-admission.json', {'synthetic_fixture_only': True})
    alarms = []
    def alarm(seconds):
        alarms.append(seconds)
        return 80 if len(alarms) == 1 else 0
    monkeypatch.setattr(evaluate.signal, 'alarm', alarm)
    monkeypatch.setattr(evaluate.signal, 'signal', lambda *args: None)
    calls = []
    def generate(*args, **kwargs):
        calls.append(True)
        assert kwargs['decoding_contract']['case_seconds'] == 30
        if len(calls) == 1:
            raise RuntimeError('Original controlled fixture failure')
        return {'status': 'answered', 'output': json.dumps(TARGET)}
    evaluate.predict_pairs('router', packet, out, object(), object(), generate=generate)
    rows = [json.loads(line) for line in (out / 'predictions.jsonl').read_text().splitlines()]
    assert len(rows) == len(calls) == 32 and sum(row['status'] == 'failed' for row in rows) == 1
    assert all(row['max_new_tokens'] == 512 and row['case_seconds_max'] == 30 for row in rows)
    closure = evaluate.read(out / 'evaluation-closed.json')
    assert closure['generation_seconds_available'] == 79 and alarms[1] == 79
    assert closure['decoding_contract'] == evaluate.read(packet / 'input-packet.json')['decoding_contract']
    assert closure['oracle_opened'] is False


def test_v3_remeasures_expanded_public_prompts_instead_of_copying_old_training_cap(tmp_path, monkeypatch):
    root, manifest, _ = diagnostic_fixture(tmp_path, monkeypatch)
    calls = []
    class NativeTokenizer:
        def apply_chat_template(self, turns, **kwargs):
            assert kwargs['truncation'] is False and kwargs['add_generation_prompt'] is True
            assert kwargs['enable_thinking'] is False
            assert evaluate.prompting.MARKER in turns[0]['content']
            assert 'ORACLE_VALUE_NEVER_IN_PACKET' not in json.dumps(turns)
            calls.append(turns)
            return {'input_ids': list(range(1153))}
    out = tmp_path / 'measured-broad'
    proof = evaluate.prepare_expanded_with_token_recon('router', root, manifest, out, NativeTokenizer(),
                                                      measured_training_max=1121)
    assert len(calls) == 16 and proof['maximum_public_input_tokens'] == 1153
    assert proof['minimum_128_rounded_context_cap'] == 1280  # higher than old training-only 1152
    assert evaluate.read(out / 'input-packet.json')['conditioning']['context_tokens_max'] == 1280
    assert proof['models_loaded'] is False and proof['truncation_enabled'] is False
    assert proof['actual_groups'] == 2 and proof['selected_cases'] == 16


@pytest.mark.parametrize('mutation', ['assistant', 'gold_field', 'train_split', 'extra_file', 'image_bytes'])
def test_packet_rejects_hidden_gold_changed_sources_and_undeclared_inputs(tmp_path, monkeypatch, mutation):
    _, _, packet_root = owned_fixture(tmp_path, monkeypatch, 'vision')
    packet = evaluate.read(packet_root / 'input-packet.json')
    selected = evaluate.read(packet_root / 'selected-inputs.json')
    if mutation == 'assistant':
        selected['inputs'][0]['messages'].append({'role': 'assistant', 'content': 'secret'})
    elif mutation == 'gold_field':
        selected['inputs'][0]['target'] = {'secret': True}
    elif mutation == 'train_split':
        selected['inputs'][0]['split'] = 'train'
    elif mutation == 'extra_file':
        evaluate.dump(packet_root / 'expected.json', {'secret': True})
    else:
        (packet_root / selected['inputs'][0]['images'][0]).write_bytes(b'changed')
    evaluate.dump(packet_root / 'selected-inputs.json', selected)
    packet['selection_sha256'] = evaluate.digest(packet_root / 'selected-inputs.json')
    evaluate.dump(packet_root / 'input-packet.json', packet)
    with pytest.raises(ValueError):
        evaluate.verify_packet(packet_root, 'vision')


def test_capsule_admission_preserves_partial_training_status_and_never_invents_resume(tmp_path, monkeypatch):
    adapter, report, model, lock = capsule_fixture(tmp_path, monkeypatch)
    result = evaluate.verify_capsule('router', adapter, report, model, lock)
    assert result['optimizer_steps'] == 2 and result['adapter_weights_changed'] is True
    assert result['training_status'] == 'partial_time_budget'
    assert result['optimizer_state_resume_exercised'] is False and result['qualified'] is False


@pytest.mark.parametrize('relative', ['other.bin', 'nested/training_args.bin', 'state.pt', 'state.pkl', 'remote.py'])
def test_capsule_only_allows_exact_opaque_trainer_metadata_not_other_pickle_or_code(tmp_path, monkeypatch, relative):
    adapter, receipt_path, model, lock = capsule_fixture(tmp_path, monkeypatch)
    path = adapter / relative
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b'Forbidden fixture bytes; do not execute or deserialize.')
    capsule = evaluate.read(adapter / 'adapter-capsule.json')
    capsule['files'][relative] = evaluate.digest(path)
    evaluate.dump(adapter / 'adapter-capsule.json', capsule)
    receipt = evaluate.read(receipt_path)
    receipt['adapter_export_sha256'] = evaluate.training.identity(capsule['files'])
    evaluate.dump(receipt_path, receipt)
    with pytest.raises(ValueError, match='executable type'):
        evaluate.verify_capsule('router', adapter, receipt_path, model, lock)


@pytest.mark.parametrize('mutation', ['weights', 'zero_steps', 'unchanged', 'no_reload', 'no_finite_step', 'environment', 'undeclared'])
def test_capsule_rejects_tamper_and_untrained_or_unproven_adapter(tmp_path, monkeypatch, mutation):
    adapter, report_path, model, lock = capsule_fixture(tmp_path, monkeypatch)
    capsule = evaluate.read(adapter / 'adapter-capsule.json')
    report = evaluate.read(report_path)
    if mutation == 'weights':
        (adapter / 'adapter_model.safetensors').write_bytes(b'tampered')
    elif mutation == 'zero_steps':
        capsule['optimizer_steps'] = report['global_step'] = 0
    elif mutation == 'unchanged':
        capsule['adapter_weights_changed'] = report['adapter_weights_changed'] = False
    elif mutation == 'no_reload':
        report['adapter_save_reload_parity'] = False
    elif mutation == 'no_finite_step':
        report['smoke']['finite_gradient_checks'] = 0
    elif mutation == 'environment':
        report['environment_lock_sha256'] = '0' * 64
    else:
        (adapter / 'surprise.py').write_text('DO NOT EXECUTE')
    evaluate.dump(adapter / 'adapter-capsule.json', capsule)
    evaluate.dump(report_path, report)
    with pytest.raises(ValueError):
        evaluate.verify_capsule('router', adapter, report_path, model, lock)


def predict_fixture(tmp_path, monkeypatch, fail=False, schema_conditioned=False):
    root, manifest, packet = owned_fixture(tmp_path, monkeypatch)
    if schema_conditioned:
        packet = tmp_path / 'conditioned'
        evaluate.prepare_packet('router', root, manifest, packet, schema_conditioned=True, context_tokens=2048)
    out = tmp_path / 'predictions'
    out.mkdir()
    evaluate.dump(out / 'adapter-admission.json', {'fixture_only': True})
    calls = []
    def generate(model, processor, task, row, mode, packet_root, seconds, **kwargs):
        assert seconds <= 14 and task == 'router'
        assert not (out / 'scores.json').exists()
        if schema_conditioned:
            assert kwargs == {'context_tokens_max': 2048}
            assert evaluate.prompting.MARKER in row['prompt'][0]['content']
        calls.append((row['id'], mode))
        if fail and len(calls) == 1:
            raise RuntimeError('Explicit fixture generation failure')
        return {'status': 'answered', 'output': json.dumps(TARGET), 'generated_tokens': 8, 'input_tokens': 4}
    # A prediction stage has no path to the original target streams. Move them
    # out of their declared location before running the generation callback.
    moved = tmp_path / 'targets_not_available_to_predict'
    root.rename(moved)
    evaluate.predict_pairs('router', packet, out, object(), object(), generate=generate)
    moved.rename(root)
    assert len(calls) == 8 and len(set(calls)) == 8
    return root, manifest, packet, out


def test_predictions_close_before_real_shared_grader_and_all_failed_attempts_remain(tmp_path, monkeypatch):
    root, manifest, packet, out = predict_fixture(tmp_path, monkeypatch, fail=True)
    assert (out / 'evaluation-closed.json').is_file() and not (out / 'scores.json').exists()
    result = evaluate.score_closed('router', root, manifest, packet, out)
    assert result['aggregate']['base']['attempts'] == result['aggregate']['adapter']['attempts'] == 4
    assert result['aggregate']['base']['exact_targets'] == 3
    assert result['aggregate']['adapter']['exact_targets'] == 4
    assert result['actual_groups'] == 2 and result['qualified'] is False
    assert result['end_to_end_accuracy'] is None


def test_schema_conditioned_pairs_share_exact_public_prompt_and_grade_without_relaxation(tmp_path, monkeypatch):
    root, manifest, packet, out = predict_fixture(tmp_path, monkeypatch, schema_conditioned=True)
    scores = evaluate.score_closed('router', root, manifest, packet, out)
    assert scores['prompt_protocol'] == evaluate.prompting.PROTOCOL
    assert scores['aggregate']['base']['exact_targets'] == scores['aggregate']['adapter']['exact_targets'] == 4
    assert scores['qualified'] is False and scores['end_to_end_accuracy'] is None
    assert 'not a training-effect comparison' in scores['comparison_scope']


def test_fatal_generation_closes_all_eight_paired_attempts_without_retry(tmp_path, monkeypatch):
    _, _, packet = owned_fixture(tmp_path, monkeypatch)
    out = tmp_path / 'fatal-predictions'
    out.mkdir()
    evaluate.dump(out / 'adapter-admission.json', {'synthetic_fixture_only': True})
    calls = []
    class OutOfMemoryError(RuntimeError):
        pass
    def generate(*args):
        calls.append(True)
        raise OutOfMemoryError('Synthetic exception; no CUDA operation')
    evaluate.predict_pairs('router', packet, out, object(), object(), generate=generate)
    rows = [json.loads(line) for line in (out / 'predictions.jsonl').read_text().splitlines()]
    assert len(calls) == 1 and len(rows) == 8
    assert sum(row['status'] == 'failed' for row in rows) == 1
    assert sum(row['status'] == 'not_run_budget' for row in rows) == 7
    assert evaluate.read(out / 'evaluation-closed.json')['oracle_opened'] is False


@pytest.mark.parametrize('mutation', ['prediction', 'selection', 'admission', 'missing_attempt', 'source_identity'])
def test_score_refuses_any_postclosure_mutation_before_opening_targets(tmp_path, monkeypatch, mutation):
    root, manifest, packet, out = predict_fixture(tmp_path, monkeypatch)
    if mutation in ('prediction', 'missing_attempt', 'source_identity'):
        rows = [json.loads(line) for line in (out / 'predictions.jsonl').read_text().splitlines()]
        if mutation == 'prediction':
            rows[0]['output'] = '{}'
        elif mutation == 'missing_attempt':
            rows.pop()
        else:
            rows[0]['group_id'] = 'wrong-source'
        (out / 'predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    elif mutation == 'selection':
        selected = evaluate.read(out / 'selected-inputs.json')
        selected['inputs'][0]['language'] = 'de'
        evaluate.dump(out / 'selected-inputs.json', selected)
    else:
        evaluate.dump(out / 'adapter-admission.json', {'changed': True})
    monkeypatch.setattr(evaluate.training, 'grade_closed_probe', lambda *args: pytest.fail('Gold grader accessed before closure verification'))
    with pytest.raises(ValueError):
        evaluate.score_closed('router', root, manifest, packet, out)
