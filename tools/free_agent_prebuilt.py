"""Verified official runtime cache on private CPU; no compilation or model execution."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import shutil
import signal
import sys
import tarfile
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.free_agent_remote import POLICY,command,digest,dump,remote_guard,stream_download  # noqa: E402

COMPRESSED_CAP=1024**3
EXPANDED_CAP=8*1024**3
ENTRY_CAP=10000


def asset_sha(item):
    return item.get('sha256') or item.get('github_digest','').removeprefix('sha256:')


def approved_assets(pins):
    policy=pins['runtime']['prebuilt']
    if policy['source_commit']!=pins['runtime']['commit'] or not re.fullmatch(r'[a-f0-9]{40}',policy['source_commit']):
        raise ValueError('Prebuilt source differs from active runtime policy')
    assets=policy['assets']
    if len(assets)!=2 or len({item['name'] for item in assets})!=2 or sum(item['bytes'] for item in assets)>COMPRESSED_CAP:
        raise ValueError('Official runtime compressed-byte budget exceeded')
    for item in assets:
        expected=f"https://github.com/ggml-org/llama.cpp/releases/download/{policy['tag']}/{item['name']}"
        if item['download_url']!=expected or Path(item['name']).name!=item['name'] or not 0<item['bytes']<=COMPRESSED_CAP or not re.fullmatch(r'[a-f0-9]{64}',asset_sha(item)):
            raise ValueError('Unpinned or nonofficial runtime asset')
    return assets


def relative_member(name,archive_root):
    if '\\' in name or '\0' in name or name.startswith('/'):
        raise ValueError('Unsafe archive member name')
    parts=PurePosixPath(name).parts
    if not parts or parts[0]!=archive_root or '..' in parts:
        raise ValueError('Archive member outside approved distribution root')
    return '/'.join(parts[1:])


def safe_extract(archive,destination,archive_root,budget):
    """Create regular files before audited internal links, never following tar links."""
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    members={}
    links={}
    with tarfile.open(archive,'r:gz') as bundle:
        for member in bundle:
            budget['entries']+=1
            budget['bytes']+=member.size
            if budget['entries']>ENTRY_CAP or budget['bytes']>EXPANDED_CAP or member.size<0:
                raise ValueError('Official runtime expanded-byte/entry budget exceeded')
            relative=relative_member(member.name,archive_root)
            if not relative and member.isdir():
                continue
            if not relative or relative in members or not (member.isfile() or member.isdir() or member.issym() or member.islnk()):
                raise ValueError('Duplicate or special archive entry')
            members[relative]=member
            if member.issym() or member.islnk():
                if '\\' in member.linkname or '\0' in member.linkname or member.linkname.startswith('/'):
                    raise ValueError('Unsafe archive link')
                target=(relative_member(member.linkname,archive_root) if member.islnk() else
                        posixpath.normpath(posixpath.join(posixpath.dirname(relative),member.linkname)))
                if target in ('','..') or target.startswith('../'):
                    raise ValueError('Archive link escapes distribution root')
                links[relative]=target
        for relative in members:
            parent=PurePosixPath(relative).parent
            while str(parent)!='.':
                if str(parent) in links or str(parent) in members and not members[str(parent)].isdir():
                    raise ValueError('Archive member traverses another link/file')
                parent=parent.parent
        def terminal(relative,seen):
            if relative in seen:
                raise ValueError('Archive link cycle')
            if relative in links:
                return terminal(links[relative],seen|{relative})
            if relative not in members:
                raise ValueError('Unresolved archive link')
            return relative
        for relative in links:
            terminal(relative,set())
        for relative,member in members.items():
            target=destination/relative
            if any(parent.is_symlink() for parent in target.parents if parent==destination or destination in parent.parents):
                raise ValueError('Archive extraction traverses existing symlink')
            if target.exists() or target.is_symlink():
                if member.isdir() and target.is_dir() and not target.is_symlink():
                    continue
                raise ValueError('Overlapping runtime distribution entries')
            if member.isdir():
                target.mkdir(parents=True,exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True,exist_ok=True)
                with bundle.extractfile(member) as source,target.open('xb') as output:
                    shutil.copyfileobj(source,output,1024*1024)
                if target.stat().st_size!=member.size:
                    raise ValueError('Truncated runtime archive member')
                target.chmod(0o755 if member.mode&0o111 else 0o644)
        # All links point directly at their already extracted audited terminal.
        for relative in links:
            target=destination/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            resolved=destination/terminal(relative,set())
            if members[relative].islnk():
                if not resolved.is_file():
                    raise ValueError('Hard link target must be a regular file')
                os.link(resolved,target)
            else:
                target.symlink_to(os.path.relpath(resolved,target.parent),target_is_directory=resolved.is_dir())


def runtime_tree(root):
    root=Path(root).resolve()
    files={}
    links={}
    for directory,dirs,names in os.walk(root,followlinks=False):
        for name in [*dirs,*names]:
            path=Path(directory)/name
            relative=path.relative_to(root).as_posix()
            if path.is_symlink():
                target=path.resolve(strict=True)
                if root not in target.parents:
                    raise ValueError('Runtime link leaves trusted distribution')
                links[relative]=os.readlink(path)
            elif path.is_file():
                files[relative]=digest(path)
            elif not path.is_dir():
                raise ValueError('Runtime contains a special filesystem object')
    if len(files)+len(links)>ENTRY_CAP or 'llama-server' not in files:
        raise ValueError('Runtime must contain a regular llama-server within entry budget')
    return {'files':files,'symlinks':links}


def verify_runtime_tree(root,expected):
    actual=runtime_tree(root)
    if actual!=expected:
        raise ValueError('Full runtime tree hashes/links differ from receipt')
    return actual


def materialize_runtime_links(root):
    """Kaggle drops output symlinks: bind each audited alias to exact target bytes."""
    root=Path(root).resolve()
    before=runtime_tree(root)
    targets=[]
    total=sum((root/name).stat().st_size for name in before['files'])
    for name,link in sorted(before['symlinks'].items()):
        path=root/name
        target=path.resolve(strict=True)
        if root not in target.parents or not target.is_file() or target.is_symlink():
            raise ValueError('Only audited internal regular-file aliases can be materialized')
        total+=target.stat().st_size
        targets.append((name,link,target,digest(target)))
    if total>EXPANDED_CAP or len(before['files'])+len(targets)>ENTRY_CAP:
        raise ValueError('Materialized runtime exceeds expanded-byte/entry budget')
    records=[]
    for index,(name,link,target,expected) in enumerate(targets):
        path=root/name
        temporary=path.parent/f'.planproof-materialized-{index}.tmp'
        if temporary.exists() or temporary.is_symlink():
            raise ValueError('Materialization scratch path already exists')
        with target.open('rb') as source,temporary.open('xb') as output:
            shutil.copyfileobj(source,output,1024*1024)
        temporary.chmod(target.stat().st_mode&0o777)
        if digest(temporary)!=expected:
            raise ValueError('Materialized runtime alias hash differs from source target')
        path.unlink()
        temporary.replace(path)
        records.append({'path':name,'original_symlink':link,'resolved_source':target.relative_to(root).as_posix(),
                        'sha256':expected,'bytes':path.stat().st_size})
    after=runtime_tree(root)
    if after['symlinks'] or after['files']!={**before['files'],**{row['path']:row['sha256'] for row in records}}:
        raise ValueError('Materialization changed an unrelated runtime file')
    return records


def copy_runtime_tree(source,destination,expected):
    verify_runtime_tree(source,expected)
    shutil.copytree(source,destination,symlinks=True)
    verify_runtime_tree(destination,expected)
    (Path(destination)/'llama-server').chmod(0o755)
    return Path(destination)/'llama-server'


def verify_cache(cache,pins):
    cache=Path(cache)
    receipt=json.loads((cache/'receipt.json').read_text())
    assets=approved_assets(pins)
    if receipt.get('schema')!='planproof-official-prebuilt-runtime-v1' or receipt.get('status')!='passed' or receipt.get('source_commit')!=pins['runtime']['commit']:
        raise ValueError('Prebuilt cache did not pass active source policy')
    observed={item['name']:item for item in receipt['assets']}
    for item in assets:
        actual=observed.get(item['name'],{})
        archive=cache/'assets'/item['name']
        if actual.get('sha256')!=asset_sha(item) or actual.get('bytes')!=item['bytes'] or not archive.is_file() or archive.stat().st_size!=item['bytes'] or digest(archive)!=asset_sha(item):
            raise ValueError('Prebuilt cache asset identity differs from active policy')
    archive=cache/'runtime-source.tar'
    if digest(archive)!=receipt['runtime_source_sha256']:
        raise ValueError('Prebuilt source archive hash mismatch')
    with tarfile.open(archive) as bundle:
        if bundle.pax_headers.get('comment')!=pins['runtime']['commit']:
            raise ValueError('Prebuilt source git-archive commit mismatch')
    verify_runtime_tree(cache/'runtime',receipt['runtime_tree'])
    if digest(cache/'runtime/llama-server')!=receipt['runtime_build']['server_sha256']:
        raise ValueError('Prebuilt server hash mismatch')
    return receipt


def prepare(out):
    remote_guard()
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    receipt={'schema':'planproof-official-prebuilt-runtime-v1','status':'running','qualified':False,
             'paid_spend_eur':0,'compilation_performed':False,'model_execution_performed':False,'assets':[]}
    previous=signal.signal(signal.SIGALRM,lambda *args:(_ for _ in ()).throw(TimeoutError('CPU runtime cache wall cap reached')))
    signal.alarm(1500)
    try:
        pins=json.loads((POLICY/'runtime-pins.json').read_text())
        assets=approved_assets(pins)
        receipt.update(source_commit=pins['runtime']['commit'],release_tag=pins['runtime']['prebuilt']['tag'],runtime_pins_sha256=digest(POLICY/'runtime-pins.json'))
        budget={'entries':0,'bytes':0}
        for item in assets:
            archive=out/'assets'/item['name']
            stream_download(item['download_url'],archive,item['bytes'],asset_sha(item))
            receipt['assets'].append({'name':item['name'],'bytes':archive.stat().st_size,'sha256':digest(archive),'download_url':item['download_url']})
            safe_extract(archive,out/'runtime',item['archive_root'],budget)
            dump(out/'receipt.json',receipt)
        server=out/'runtime/llama-server'
        if server.is_symlink():
            raw=server.read_bytes()
            server.unlink()
            server.write_bytes(raw)
        if not server.is_file():
            raise ValueError('Official distribution lacks llama-server')
        server.chmod(0o755)
        receipt['materialized_aliases']=materialize_runtime_links(out/'runtime')
        receipt['transport_contract']='Exact regular files only: Kaggle output transport drops symbolic links'
        with tempfile.TemporaryDirectory(prefix='planproof-release-source-') as scratch:
            source=Path(scratch)
            for args in (['git','init'],['git','remote','add','origin','https://github.com/ggml-org/llama.cpp.git'],
                         ['git','fetch','--depth','1','origin',pins['runtime']['commit']],['git','checkout','--detach','FETCH_HEAD']):
                command(args,out/('source-'+args[1]+'.log'),cwd=source,timeout=300)
            command(['git','archive','--format=tar','--output',out/'runtime-source.tar','HEAD'],out/'source-archive.log',cwd=source,timeout=120)
        receipt.update(runtime_source_sha256=digest(out/'runtime-source.tar'),runtime_tree=runtime_tree(out/'runtime'),
                       runtime_build={'kind':'official-prebuilt','server_sha256':digest(server)},extraction_budget_observed=budget,status='passed')
        dump(out/'receipt.json',receipt)
        verify_cache(out,pins)
    except BaseException as exc:
        receipt.update(status='failed',error_type=type(exc).__name__)
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)
        receipt['elapsed_wall_seconds']=time.monotonic()-started
        dump(out/'receipt.json',receipt)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    prepare(parser.parse_args().out)
