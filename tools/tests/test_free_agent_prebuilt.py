"""Synthetic archive/hash contracts; no downloaded binaries or model execution."""
import io
from pathlib import Path
import sys
import tarfile

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools import free_agent_prebuilt as prebuilt  # noqa: E402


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
