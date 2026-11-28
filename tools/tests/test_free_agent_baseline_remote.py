"""GPU orchestration metadata/failure contracts; no binaries or models executed."""
import io
import json
from pathlib import Path
import sys
import tarfile

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools import free_agent_baseline_remote as baseline  # noqa: E402


def runtime_packet(tmp_path):
    cache=tmp_path/'cache'
    cache.mkdir()
    preflight=tmp_path/'preflight'
    binary=preflight/'llama-runtime/llama-server'
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b'synthetic executable identity; never executed')
    commit='a'*40
    archive=cache/'llama-source.tar'
    with tarfile.open(archive,'w',format=tarfile.PAX_FORMAT,pax_headers={'comment':commit}) as bundle:
        member=tarfile.TarInfo('source.txt')
        member.size=6
        bundle.addfile(member,io.BytesIO(b'source'))
    baseline.dump(cache/'receipt.json',{'runtime_source_sha256':baseline.digest(archive)})
    baseline.dump(preflight/'receipt.json',{'status':'passed','multimodal_tool_smoke':{'passed':True},
        'server':{'backend_diagnostic':{'status':'passed'},'gpu_allocation':{'all_gpu_layers':True,'gpu0_memory_increase_mib':2048}},
        'runtime_build':{'server_sha256':baseline.digest(binary)}})
    return preflight,cache,{'runtime':{'commit':commit}},binary


def test_preflight_binary_and_source_commit_must_all_agree(tmp_path):
    preflight,cache,pins,binary=runtime_packet(tmp_path)
    actual,proof=baseline.verified_runtime(preflight,cache,pins)
    assert actual==binary and proof['runtime_commit']==pins['runtime']['commit']
    assert proof['actual_preflight_passed'] is True
    pins['runtime']['commit']='b'*40
    with pytest.raises(RuntimeError,match='commit'):
        baseline.verified_runtime(preflight,cache,pins)
    pins['runtime']['commit']='a'*40
    binary.write_bytes(b'changed')
    with pytest.raises(RuntimeError,match='hash'):
        baseline.verified_runtime(preflight,cache,pins)


def test_failed_preflight_never_requests_a_rebuild_or_accepts_cached_weights(tmp_path):
    preflight,cache,pins,_=runtime_packet(tmp_path)
    receipt=json.loads((preflight/'receipt.json').read_text())
    receipt['status']='failed'
    baseline.dump(preflight/'receipt.json',receipt)
    with pytest.raises(RuntimeError,match='passed'):
        baseline.verified_runtime(preflight,cache,pins)
    receipt['status']='passed'
    receipt['multimodal_tool_smoke']['passed']=False
    baseline.dump(preflight/'receipt.json',receipt)
    with pytest.raises(RuntimeError,match='preflight'):
        baseline.verified_runtime(preflight,cache,pins)


def test_visual_labels_without_actual_cuda_allocation_never_admit_baseline(tmp_path):
    preflight,cache,pins,_=runtime_packet(tmp_path)
    receipt=json.loads((preflight/'receipt.json').read_text())
    receipt['server']['gpu_allocation']['gpu0_memory_increase_mib']=0
    baseline.dump(preflight/'receipt.json',receipt)
    with pytest.raises(RuntimeError,match='CUDA'):
        baseline.verified_runtime(preflight,cache,pins)


def test_model_cache_bytes_and_content_hash_are_verified(tmp_path):
    root=tmp_path/'gguf/Qwen3.5-4B'
    root.mkdir(parents=True)
    path=root/'synthetic.gguf'
    path.write_bytes(b'owned fake weight identity, not a model')
    pin={'family':'Qwen3.5-4B','quantized_repository':'synthetic','quantized_revision':'synthetic',
         'files':[{'filename':path.name,'bytes':path.stat().st_size,'sha256_from_lfs_metadata':baseline.digest(path)}]}
    actual,proof=baseline.verified_model(tmp_path,pin)
    assert actual==root and proof['files'][0]['bytes']==path.stat().st_size
    path.write_bytes(b'wrong identity')
    with pytest.raises(RuntimeError,match='SHA256'):
        baseline.verified_model(tmp_path,pin)


def test_partial_or_unconfirmed_cpu_offload_never_passes():
    assert baseline.offload_summary('load_tensors: offloaded 33/33 layers to GPU')['all_gpu_layers']
    for text in ('offloaded 12/33 layers to GPU','offloaded 0/0 layers to GPU','No offload information'):
        with pytest.raises(RuntimeError):
            baseline.offload_summary(text)


def test_interrupted_stream_preserves_original_and_recovers_only_terminal_source_bound_child(tmp_path):
    cases=[{'id':'a','source_sha256':'source-a'},{'id':'b','source_sha256':'source-b'},{'id':'c','source_sha256':'source-c'}]
    out=tmp_path/'evaluation'
    out.mkdir()
    original=json.dumps({'id':'a','source_sha256':'source-a','status':'completed'})+'\n{"partial"'
    (out/'predictions.jsonl').write_text(original)
    baseline.dump(out/'attempts/b.json',{'id':'b','source_sha256':'source-b','status':'failed'})
    closure=baseline.close_interrupted(out,cases,'manifest-source')
    assert (out/'interrupted-predictions.original.jsonl').read_text()==original
    predictions=[json.loads(line) for line in (out/'predictions.jsonl').read_text().splitlines()]
    assert [row['id'] for row in predictions]==['a','b','c']
    assert predictions[1]['recovered_from_terminal_child']
    assert predictions[2]['status']=='not_run_supervisor_budget'
    assert closure['oracle_opened'] is False
    assert baseline.close_interrupted(out,cases,'manifest-source')==closure
    assert not (out/'synthetic-score.json').exists()


def test_closed_stream_is_immutable_and_unknown_or_duplicate_ids_refuse(tmp_path):
    cases=[{'id':'a','source_sha256':'source-a'}]
    out=tmp_path/'closed'
    out.mkdir()
    baseline.close_interrupted(out,cases,'manifest')
    (out/'predictions.jsonl').write_text('changed')
    with pytest.raises(ValueError,match='closed'):
        baseline.close_interrupted(out,cases,'manifest')
    out=tmp_path/'unknown'
    out.mkdir()
    (out/'predictions.jsonl').write_text(json.dumps({'id':'foreign','source_sha256':'source-a'})+'\n')
    with pytest.raises(ValueError,match='Unexpected'):
        baseline.close_interrupted(out,cases,'manifest')


def test_comparison_requires_both_six_actual_attempts_and_completed_evaluators():
    completed={'status':'completed','evaluation_status':'completed','actual_case_attempts':6,'closed_case_count':6}
    assert baseline.comparison_state([dict(completed),dict(completed)])
    assert not baseline.comparison_state([dict(completed)])
    assert not baseline.comparison_state([dict(completed),{**completed,'actual_case_attempts':5}])
    assert not baseline.comparison_state([dict(completed),{**completed,'evaluation_status':'adapter_gate_failed'}])
    assert not baseline.comparison_state([dict(completed),{**completed,'status':'failed'}])


def test_prebuilt_baseline_requires_actual_preflight_library_and_source_binding(tmp_path,monkeypatch):
    preflight,cache,pins,binary=runtime_packet(tmp_path)
    from tools.free_agent_prebuilt import runtime_tree
    library=binary.parent/'libggml.so'
    library.write_bytes(b'owned library identity')
    tree=runtime_tree(binary.parent)
    source=preflight/'runtime-source.tar'
    source.write_bytes((cache/'llama-source.tar').read_bytes())
    cached={'runtime_tree':tree,'runtime_build':{'server_sha256':baseline.digest(binary)},
            'runtime_source_sha256':baseline.digest(source),'source_commit':pins['runtime']['commit']}
    proof=json.loads((preflight/'receipt.json').read_text())
    proof.update(runtime_tree=tree,source_commit=pins['runtime']['commit'],
                 prebuilt_cache={'receipt_sha256':baseline.digest(cache/'receipt.json')})
    baseline.dump(preflight/'receipt.json',proof)
    pins['runtime']['prebuilt']={'tag':'synthetic'}
    monkeypatch.setattr(baseline,'mounted',lambda relative:cache/'runtime')
    monkeypatch.setattr(baseline,'verify_cache',lambda *args:cached)
    actual,receipt=baseline.verified_runtime(preflight,tmp_path/'ignored-old-GGUF-source',pins)
    assert actual==binary and receipt['runtime_tree']==tree
    library.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hashes'):
        baseline.verified_runtime(preflight,cache,pins)
