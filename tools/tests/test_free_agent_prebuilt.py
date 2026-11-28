"""Synthetic archive/hash contracts; no downloaded binaries or model execution."""
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools import free_agent_prebuilt as prebuilt  # noqa: E402
from tools import free_agent_gpu as gpu  # noqa: E402


def archive(path,entries):
    with tarfile.open(path,'w:gz') as bundle:
        for name,kind,value in entries:
            member=tarfile.TarInfo(name)
            if kind=='file':
                member.size=len(value)
                bundle.addfile(member,io.BytesIO(value))
            else:
                member.type=tarfile.SYMTYPE if kind=='link' else tarfile.LNKTYPE if kind=='hard' else tarfile.FIFOTYPE
                member.linkname=value
                bundle.addfile(member)


def test_complete_runtime_hashes_copy_and_internal_links(tmp_path):
    source=tmp_path/'source.tar.gz'
    archive(source,[('bundle/llama-server','file',b'fake never executed'),('bundle/lib.so.1','file',b'library'),
                    ('bundle/lib.so','link','lib.so.1'),('bundle/LICENSE','file',b'license')])
    root=tmp_path/'runtime'
    prebuilt.safe_extract(source,root,'bundle',{'entries':0,'bytes':0})
    manifest=prebuilt.runtime_tree(root)
    assert manifest['symlinks']=={'lib.so':'lib.so.1'}
    copied=prebuilt.copy_runtime_tree(root,tmp_path/'copied',manifest)
    assert copied.is_file() and (copied.parent/'lib.so').read_bytes()==b'library'
    (root/'lib.so.1').write_bytes(b'mutated')
    with pytest.raises(ValueError,match='hashes'):
        prebuilt.verify_runtime_tree(root,manifest)


def test_materialized_library_aliases_survive_observed_kaggle_symlink_dropping_transport(tmp_path):
    # Actual CPU transport diagnostic20261117: all55 regular file hashes survived,
    # all10SO symlinks disappeared, and no other paths changed. Recreate that rule.
    source=tmp_path/'source.tar.gz'
    entries=[('bundle/llama-server','file',b'fake never executed')]
    for stem in ('ggml-base','ggml','llama-common','llama','mtmd'):
        entries.extend([(f'bundle/lib{stem}.so.1.0.0','file',f'owned {stem} library'.encode()),
                        (f'bundle/lib{stem}.so','link',f'lib{stem}.so.1.0.0'),
                        (f'bundle/lib{stem}.so.1','link',f'lib{stem}.so.1.0.0')])
    archive(source,entries)
    root=tmp_path/'runtime'
    prebuilt.safe_extract(source,root,'bundle',{'entries':0,'bytes':0})
    original_manifest=prebuilt.runtime_tree(root)
    expected_links=original_manifest['symlinks']
    assert len(expected_links)==10
    lost_links=tmp_path/'observed-old-transport'
    lost_links.mkdir()
    for path in root.iterdir():
        if not path.is_symlink():
            (lost_links/path.name).write_bytes(path.read_bytes())
    with pytest.raises(ValueError,match='hashes'):
        prebuilt.verify_runtime_tree(lost_links,original_manifest)
    records=prebuilt.materialize_runtime_links(root)
    manifest=prebuilt.runtime_tree(root)
    assert len(records)==10 and manifest['symlinks']=={}
    for row in records:
        assert row['original_symlink']==expected_links[row['path']]
        assert (root/row['path']).read_bytes()==(root/row['resolved_source']).read_bytes()
        assert row['sha256']==manifest['files'][row['path']]
    transported=tmp_path/'transported'
    transported.mkdir()
    for path in root.iterdir():
        if not path.is_symlink():
            (transported/path.name).write_bytes(path.read_bytes())
    assert prebuilt.verify_runtime_tree(transported,manifest)==manifest
    (transported/'unapproved.so').write_bytes(b'arbitrary extra')
    with pytest.raises(ValueError,match='hashes'):
        prebuilt.verify_runtime_tree(transported,manifest)


def test_materialization_respects_expanded_budget_and_refuses_external_links(tmp_path,monkeypatch):
    root=tmp_path/'runtime'
    root.mkdir()
    (root/'llama-server').write_bytes(b'fake')
    (root/'lib.so.1').write_bytes(b'owned library')
    (root/'lib.so').symlink_to('lib.so.1')
    monkeypatch.setattr(prebuilt,'EXPANDED_CAP',20)
    with pytest.raises(ValueError,match='budget'):
        prebuilt.materialize_runtime_links(root)
    assert (root/'lib.so').is_symlink()
    (root/'lib.so').unlink()
    (tmp_path/'outside.so').write_bytes(b'external')
    (root/'lib.so').symlink_to('../outside.so')
    with pytest.raises(ValueError,match='trusted'):
        prebuilt.materialize_runtime_links(root)


@pytest.mark.parametrize('entries',[
    [('../escape','file',b'bad')], [('/bundle/escape','file',b'bad')],
    [('bundle/link','link','../../outside')], [('bundle/link','link','/outside')],
    [('bundle/a','link','b'),('bundle/b','link','a')], [('bundle/fifo','fifo','')],
    [('bundle/a','link','missing')],
    [('bundle/a','file',b'x'),('bundle/a','file',b'y')],
    [('bundle/a','link','target'),('bundle/target','file',b'x'),('bundle/a/child','file',b'y')]
])
def test_unsafe_or_ambiguous_archives_refuse(tmp_path,entries):
    source=tmp_path/'source.tar.gz'
    archive(source,entries)
    with pytest.raises(ValueError):
        prebuilt.safe_extract(source,tmp_path/'runtime','bundle',{'entries':0,'bytes':0})
    assert not (tmp_path/'outside').exists()


def test_entry_and_expanded_budgets_are_shared_between_assets(tmp_path,monkeypatch):
    source=tmp_path/'source.tar.gz'
    archive(source,[('bundle/large','file',b'012345')])
    monkeypatch.setattr(prebuilt,'EXPANDED_CAP',5)
    with pytest.raises(ValueError,match='budget'):
        prebuilt.safe_extract(source,tmp_path/'runtime','bundle',{'entries':0,'bytes':0})
    monkeypatch.setattr(prebuilt,'EXPANDED_CAP',100)
    monkeypatch.setattr(prebuilt,'ENTRY_CAP',2)
    with pytest.raises(ValueError,match='budget'):
        prebuilt.safe_extract(source,tmp_path/'runtime2','bundle',{'entries':2,'bytes':0})


def test_official_asset_policy_requires_source_commit_and_total_compressed_budget():
    item={'name':'runtime.tar.gz','bytes':1,'sha256':'a'*64,
          'download_url':'https://github.com/ggml-org/llama.cpp/releases/download/b1/runtime.tar.gz'}
    other={**item,'name':'cudart.tar.gz','download_url':'https://github.com/ggml-org/llama.cpp/releases/download/b1/cudart.tar.gz'}
    pins={'runtime':{'commit':'b'*40,'prebuilt':{'tag':'b1','source_commit':'b'*40,'assets':[dict(item),other]}}}
    assert len(prebuilt.approved_assets(pins))==2
    pins['runtime']['prebuilt']['source_commit']='c'*40
    with pytest.raises(ValueError,match='source'):
        prebuilt.approved_assets(pins)
    pins['runtime']['prebuilt']['source_commit']='b'*40
    pins['runtime']['prebuilt']['assets'][0]['download_url']='https://untrusted.example/runtime.tar.gz'
    with pytest.raises(ValueError,match='official'):
        prebuilt.approved_assets(pins)


def cache_packet(tmp_path):
    cache=tmp_path/'cache'
    runtime=cache/'runtime'
    runtime.mkdir(parents=True)
    (runtime/'llama-server').write_bytes(b'fake never executed')
    (runtime/'libggml.so').write_bytes(b'owned library identity')
    assets=[]
    observed=[]
    for name,raw in (('runtime.tar.gz',b'fake-runtime'),('cudart.tar.gz',b'fake-cudart')):
        path=cache/'assets'/name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        item={'name':name,'bytes':len(raw),'sha256':prebuilt.digest(path),
              'download_url':'https://github.com/ggml-org/llama.cpp/releases/download/b1/'+name}
        assets.append(item)
        observed.append(item)
    pins={'runtime':{'commit':'b'*40,'prebuilt':{'tag':'b1','source_commit':'b'*40,'assets':assets}}}
    with tarfile.open(cache/'runtime-source.tar','w',format=tarfile.PAX_FORMAT,pax_headers={'comment':'b'*40}) as bundle:
        # A global PAX header must precede a real source member. A header-only
        # archive is not a valid stand-in for git archive and cannot be reopened.
        raw=b'owned synthetic source; never executed'
        member=tarfile.TarInfo('source.txt')
        member.size=len(raw)
        bundle.addfile(member,io.BytesIO(raw))
    receipt={'schema':'planproof-official-prebuilt-runtime-v1','status':'passed','source_commit':'b'*40,
             'assets':observed,'runtime_source_sha256':prebuilt.digest(cache/'runtime-source.tar'),
             'runtime_tree':prebuilt.runtime_tree(runtime),'runtime_build':{'server_sha256':prebuilt.digest(runtime/'llama-server')}}
    prebuilt.dump(cache/'receipt.json',receipt)
    return cache,pins,receipt


def test_cache_assets_source_commit_and_library_tree_are_bound(tmp_path):
    cache,pins,receipt=cache_packet(tmp_path)
    assert prebuilt.verify_cache(cache,pins)==receipt
    (cache/'runtime/libggml.so').write_bytes(b'changed library')
    with pytest.raises(ValueError,match='hashes'):
        prebuilt.verify_cache(cache,pins)


def test_prebuilt_selection_never_falls_back_to_compiling_old_model_cache(tmp_path,monkeypatch):
    policy=tmp_path/'policy'
    policy.mkdir()
    (policy/'runtime-pins.json').write_text(json.dumps({'runtime':{'prebuilt':{'tag':'b1'}}}))
    monkeypatch.setattr(gpu,'POLICY',policy)
    monkeypatch.setattr(gpu,'mounted',lambda relative:(_ for _ in ()).throw(RuntimeError('missing prebuilt')))
    monkeypatch.setattr(gpu,'build_runtime',lambda *args:pytest.fail('must not compile'))
    with pytest.raises(RuntimeError,match='missing prebuilt'):
        gpu.runtime_from_cache(tmp_path/'old-cache',tmp_path/'out',{})


def test_gpu_reuse_copies_all_verified_libraries_and_source_proof(tmp_path,monkeypatch):
    cache,pins,proof=cache_packet(tmp_path)
    policy=tmp_path/'policy'
    policy.mkdir()
    prebuilt.dump(policy/'runtime-pins.json',pins)
    monkeypatch.setattr(gpu,'POLICY',policy)
    monkeypatch.setattr(gpu,'mounted',lambda relative:cache/'runtime')
    output=tmp_path/'gpu-output'
    output.mkdir()
    receipt={}
    binary=gpu.runtime_from_cache(tmp_path/'ignored-old-cache',output,receipt)
    assert binary.read_bytes()==b'fake never executed'
    assert (binary.parent/'libggml.so').read_bytes()==b'owned library identity'
    assert receipt['runtime_tree']==proof['runtime_tree']
    assert prebuilt.digest(output/'runtime-source.tar')==proof['runtime_source_sha256']


def test_server_help_and_worker_use_only_trusted_runtime_library_directories(tmp_path,monkeypatch):
    root=tmp_path/'runtime'
    root.mkdir()
    binary=root/'llama-server'
    binary.write_bytes(b'fake never executed')
    library=root/'nested/libggml.so'
    library.parent.mkdir()
    library.write_bytes(b'owned library')
    calls=[]
    process=SimpleNamespace(poll=lambda:None)
    monkeypatch.setenv('LD_LIBRARY_PATH','/untrusted/image/cuda13')
    monkeypatch.setenv('LD_PRELOAD','/untrusted/preload.so')
    env={'LD_LIBRARY_PATH':prebuilt.os.pathsep.join([str(root),str(library.parent)]),'CUDA_VISIBLE_DEVICES':'0'}
    loader={'trusted_runtime_directories':[str(root),str(library.parent)],'validated_system_driver_directories':[{'directory':'/validated-driver'}]}
    monkeypatch.setattr(gpu,'backend_diagnostics',lambda *args:(env,{'status':'passed','loader':loader}))
    snapshots=iter([['Tesla T4, 15360 MiB, 0 MiB, 580.178'],['Tesla T4, 15360 MiB, 4096 MiB, 580.178']])
    monkeypatch.setattr(gpu,'gpu_snapshot',lambda:next(snapshots))
    def help_probe(*args,**kwargs):
        calls.append(kwargs['env'])
        return SimpleNamespace(returncode=0,stdout='--fit --flash-attn',stderr='')
    def spawn(*args,**kwargs):
        calls.append(kwargs['env'])
        kwargs['stdout'].write('offloaded 33/33 layers to GPU\n')
        kwargs['stdout'].flush()
        return process
    monkeypatch.setattr(gpu.subprocess,'run',help_probe)
    monkeypatch.setattr(gpu.subprocess,'Popen',spawn)
    monkeypatch.setattr(gpu,'local_json',lambda *args,**kwargs:{'status':'ok'})
    actual,log,receipt=gpu.start_server(binary,tmp_path,'owned',tmp_path)
    log.close()
    assert actual is process and receipt['load_seconds']>=0
    assert len(calls)==2 and calls[0]==calls[1]
    assert calls[0]['LD_LIBRARY_PATH'].split(prebuilt.os.pathsep)==[str(root),str(library.parent)]
    assert 'LD_PRELOAD' not in calls[0]


@pytest.mark.parametrize('log,before,after',[
    ('CPU model loaded',0,0),('offloaded 0/33 layers to GPU',0,0),
    ('offloaded 12/33 layers to GPU',0,4000),('offloaded 33/33 layers to GPU',0,0),
    ('offloaded 33/33 layers to GPU',4000,4000)
])
def test_cpu_fallback_and_unallocated_gpu_refuse_before_image_calls(log,before,after):
    row=lambda used:[f'Tesla T4, 15360 MiB, {used} MiB, 580.178']
    with pytest.raises(RuntimeError):
        gpu.gpu_allocation_proof(log,row(before),row(after))


def test_complete_cuda_offload_requires_observed_increased_t4_memory():
    row=lambda used:[f'Tesla T4, 15360 MiB, {used} MiB, 580.178']
    proof=gpu.gpu_allocation_proof('offloaded 33/33 layers to GPU',row(0),row(4096))
    assert proof['all_gpu_layers'] and proof['gpu0_memory_increase_mib']==4096


def test_environment_keeps_validated_system_driver_after_matched_runtime_libraries(tmp_path,monkeypatch):
    (tmp_path/'libggml-cuda.so').write_bytes(b'owned fake library')
    monkeypatch.setenv('LD_LIBRARY_PATH','/untrusted/cuda13:/usr/lib64-nvidia')
    monkeypatch.setenv('LD_PRELOAD','/untrusted/preload')
    monkeypatch.setattr(gpu.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(stdout='',returncode=0))
    monkeypatch.setattr(gpu,'validated_driver_directory',lambda path:{'directory':'/usr/lib64-nvidia','driver':'/usr/lib64-nvidia/libcuda.so.1','driver_sha256':'owned'} if path=='/usr/lib64-nvidia' else None)
    env,proof=gpu.runtime_environment(tmp_path/'llama-server')
    assert env['LD_LIBRARY_PATH'].split(prebuilt.os.pathsep)==[str(tmp_path),'/usr/lib64-nvidia']
    assert env['GGML_BACKEND_PATH']==str(tmp_path/'libggml-cuda.so')
    assert 'LD_PRELOAD' not in env and proof['validated_system_driver_directories']


@pytest.mark.parametrize('device_output,link_output',[
    ('Available devices:','libcuda.so.1 => not found'),
    ('CUDA0: Tesla T4','libcuda.so.1 => not found'),
    ('CPU: x64','libcuda.so.1 => /validated/libcuda.so.1')
])
def test_backend_diagnostic_refuses_missing_cuda_or_unresolved_dependencies(tmp_path,monkeypatch,device_output,link_output):
    loader={'validated_system_driver_directories':[{'directory':'/validated'}]}
    monkeypatch.setattr(gpu,'runtime_environment',lambda *args:({},loader))
    def metadata(args,**kwargs):
        return SimpleNamespace(returncode=0,stdout=link_output if args[0]=='ldd' else device_output,stderr='')
    monkeypatch.setattr(gpu.subprocess,'run',metadata)
    with pytest.raises(RuntimeError,match='before model'):
        gpu.backend_diagnostics(tmp_path/'llama-server',tmp_path)
    receipt=json.loads((tmp_path/'cuda-backend-diagnostic.json').read_text())
    assert receipt['status']=='failed' and receipt['model_loaded'] is False


def test_native_visual_probe_requires_string_tool_choice_and_exact_unchanged_labels(monkeypatch):
    font=Path(__file__).resolve().parents[1]/'free_agent_assets/render-font/DejaVuSans.ttf'
    monkeypatch.setenv('PLANPROOF_FREE_FONT_PATH',str(font))
    labels=iter(['PP7','PP9'])
    bodies=[]
    def response(path,body,**kwargs):
        bodies.append(body)
        return {'choices':[{'message':{'tool_calls':[{'function':{'name':'report_visible_label','arguments':json.dumps({'label':next(labels)})}}]}}]}
    monkeypatch.setattr(gpu,'local_json',response)
    proof=gpu.image_and_native_tool_smoke('owned')
    assert proof['passed'] and [row['expected'] for row in proof['cases']]==['PP7','PP9']
    assert all(body['tool_choice']=='required' and len(body['tools'])==1 for body in bodies)
    args=gpu.server_arguments(Path('/owned/llama-server'),Path('/owned/models'),'owned')
    assert args[args.index('--image-min-tokens')+1]=='1024'
    assert args[args.index('--device')+1]=='CUDA0'
    assert args[args.index('--mmproj-device')+1]=='CUDA0'
