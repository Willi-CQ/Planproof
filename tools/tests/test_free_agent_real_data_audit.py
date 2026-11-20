"""Negative fixture tests for the physical train/holdout archive boundary."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

from tools.free_agent_real_data_audit import assert_blind_classification, benchmark_decoded_hash, canonical, decoded_fingerprints, file_sha, inspect_shard


def package(tmp_path, extra=None):
    path=tmp_path/'train.tar.gz'
    data={'qa/train.jsonl':b'{}\n','contracts.json':b'{}\n'}
    manifest={'shard_split':'train','other_split_images_or_answers_included':False,
              'files':{k:hashlib.sha256(v).hexdigest() for k,v in data.items()}}
    raw=canonical(manifest).encode()
    with tarfile.open(path,'w:gz') as archive:
        for name,value in {**data,'manifest.json':raw}.items():
            member=tarfile.TarInfo(name)
            member.size=len(value)
            archive.addfile(member,io.BytesIO(value))
        if extra:
            member=tarfile.TarInfo(extra)
            member.size=2
            archive.addfile(member,io.BytesIO(b'{}'))
    return path,{'sha256':file_sha(path),'manifest_sha256':hashlib.sha256(raw).hexdigest()}


def test_actual_archive_contents_match_the_train_manifest(tmp_path):
    path,receipt=package(tmp_path)
    assert inspect_shard(path,'train',receipt)['other_split_files']==0


@pytest.mark.parametrize('name',['qa/test.jsonl','images/validation/secret.png','../keys.json','/tmp/keys','unlisted.json'])
def test_test_or_unlisted_files_cannot_hide_in_training_archive(tmp_path,name):
    path,receipt=package(tmp_path,name)
    with pytest.raises(ValueError):
        inspect_shard(path,'train',receipt)


def test_archive_bytes_are_bound_to_actual_package_receipt(tmp_path):
    path,receipt=package(tmp_path)
    receipt['sha256']='0'*64
    with pytest.raises(ValueError,match='Package hash'):
        inspect_shard(path,'train',receipt)


def test_shard_manifest_bytes_are_independently_bound(tmp_path):
    path,receipt=package(tmp_path)
    receipt['manifest_sha256']='0'*64
    with pytest.raises(ValueError,match='manifest binding'):
        inspect_shard(path,'train',receipt)


def test_wrong_split_name_is_rejected(tmp_path):
    path,receipt=package(tmp_path)
    with pytest.raises(ValueError):
        inspect_shard(path,'test',receipt)


def test_independent_audit_rejects_hidden_visual_class_in_text_router():
    with pytest.raises(ValueError,match='hidden visual class'):
        assert_blind_classification({'task':'classify'},{'target':{'scope':{'category':'window'}}})


def test_independent_audit_allows_bounded_class_blind_inspection():
    assert_blind_classification({'task':'classify'},{'target':{'scope':{'category':'object'}}})


def test_decoded_exclusion_hash_matches_the_benchmark_size_prefix():
    from PIL import Image
    image=Image.new('RGB',(4,3),'white')
    expected=hashlib.sha256(b'(4, 3)'+image.tobytes()).hexdigest()
    assert benchmark_decoded_hash(image)==expected
    assert benchmark_decoded_hash(image)!=hashlib.sha256(image.tobytes()).hexdigest()
    assert decoded_fingerprints(image)=={
        expected,hashlib.sha256(image.tobytes()).hexdigest(),
        hashlib.sha256(b'(3, 4, 3)'+image.tobytes()).hexdigest()}


def test_decoded_alias_hash_ignores_file_encoding_but_binds_dimensions():
    from PIL import Image
    image=Image.new('RGB',(4,3),'white')
    png,bmp=io.BytesIO(),io.BytesIO()
    image.save(png,format='PNG')
    image.save(bmp,format='BMP')
    assert hashlib.sha256(png.getvalue()).digest()!=hashlib.sha256(bmp.getvalue()).digest()
    assert benchmark_decoded_hash(Image.open(io.BytesIO(png.getvalue())))==benchmark_decoded_hash(Image.open(io.BytesIO(bmp.getvalue())))
    reshaped=Image.frombytes('RGB',(3,4),image.tobytes())
    assert benchmark_decoded_hash(reshaped)!=benchmark_decoded_hash(image)


def exclusion_fixture(tmp_path,monkeypatch,which):
    from PIL import Image
    from tools import free_agent_real_data_audit as audit
    original=Image.new('RGB',(4,3),'white')
    if which.startswith('alpha_'):
        original=Image.new('RGBA',(1200,80),(4,8,12,0))
        original.paste((0,128,255,128),(300,20,900,60))
    delivered=original.resize((2,2))
    tagged=which in ('alpha_equal','alpha_wrong')
    if tagged:
        delivered=(Image.alpha_composite(Image.new('RGBA',original.size,'white'),original).convert('RGB')
                   if which=='alpha_equal' else original.convert('RGB'))
        delivered.thumbnail((960,960))
    original_bytes,delivered_bytes=io.BytesIO(),io.BytesIO()
    original.save(original_bytes,format='PNG')
    delivered.save(delivered_bytes,format='PNG')
    row={'source_id':'floorplancad:0000-0001','group_id':'floorplancad-project:0000',
         'provenance':{'dataset':'FloorPlanCAD'}}
    prompt=tmp_path/'prompts'
    (prompt/'qa').mkdir(parents=True)
    packages={}
    for split in ('train','validation','test'):
        (prompt/'qa'/f'{split}.jsonl').write_text(json.dumps(row)+'\n' if split=='train' else '')
        name=split+'.tar.gz'
        with tarfile.open(tmp_path/name,'w:gz') as archive:
            if split=='train':
                metadata={'source_id':row['source_id'],'source_png_sha256':hashlib.sha256(original_bytes.getvalue()).hexdigest()}
                if tagged:
                    metadata['raster_policy']=audit.CAD_RASTER_POLICY
                data={'images/train/floorplancad-0000-0001.png':delivered_bytes.getvalue(),
                    'source_annotations/train/floorplancad-0000-0001.json':json.dumps(metadata).encode()}
                for path,raw in data.items():
                    member=tarfile.TarInfo(path)
                    member.size=len(raw)
                    archive.addfile(member,io.BytesIO(raw))
        packages[split]={'path':name}
    native=tmp_path/'native.tar.xz'
    with tarfile.open(native,'w:xz') as archive:
        raw=original_bytes.getvalue()
        member=tarfile.TarInfo('0000-0001.png')
        member.size=len(raw)
        archive.addfile(member,io.BytesIO(raw))
    original_file_sha=audit.file_sha
    # This is a deliberately simulated tiny archive; actual runs bind the real
    # official1.46GB archive. No dataset/performance evidence comes from fixtures.
    monkeypatch.setattr(audit,'file_sha',lambda p:'02502270b69bab90b67c1a3c45e89afd31733cafe61a6389054a5d9d3122b8ef' if Path(p)==native else original_file_sha(p))
    excluded=[]
    if which=='native':
        excluded=[benchmark_decoded_hash(original)]
    elif which=='delivered':
        excluded=[benchmark_decoded_hash(delivered)]
    elif which=='native_legacy':
        excluded=[hashlib.sha256(original.tobytes()).hexdigest()]
    elif which.startswith('alpha_') and not tagged:
        raw = original.convert('RGB')
        if which.startswith('alpha_visible_'):
            raw = Image.alpha_composite(Image.new('RGBA',original.size,'white'),original).convert('RGB')
        if which.endswith('_thumb'):
            raw.thumbnail((960,960))
        excluded = [benchmark_decoded_hash(raw)]
    path=tmp_path/'exclusions.json'
    path.write_text(json.dumps({'schema':'planproof-qualification-exclusions-v1',
        'group_ids':[],'source_sha256':[],'decoded_sha256':excluded}))
    return lambda:audit.inspect_exclusions(prompt,tmp_path,packages,path,native)


@pytest.mark.parametrize('which',['native','native_legacy','alpha_legacy_native','alpha_visible_native',
                                  'alpha_legacy_thumb','alpha_visible_thumb'])
def test_excluded_native_pixels_cannot_be_hidden_by_resizing(tmp_path,monkeypatch,which):
    run=exclusion_fixture(tmp_path,monkeypatch,which)
    with pytest.raises(ValueError,match='excluded_original_CAD_pixels_or_file'):
        run()


def test_excluded_delivered_pixels_are_also_rejected(tmp_path,monkeypatch):
    run=exclusion_fixture(tmp_path,monkeypatch,'delivered')
    with pytest.raises(ValueError,match='excluded_delivered_pixels_or_file'):
        run()


def test_clean_native_and_delivered_pixel_cohort_passes(tmp_path,monkeypatch):
    result=exclusion_fixture(tmp_path,monkeypatch,'clean')()
    assert result['overlap_matches']==0
    assert result['native_CAD_images_checked']==result['delivered_images_checked']==1


def test_audit_rejects_discarded_alpha_in_newly_prepared_package(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='registered rendering'):
        exclusion_fixture(tmp_path,monkeypatch,'alpha_wrong')()


def test_audit_accepts_visible_pixels_in_newly_prepared_package(tmp_path,monkeypatch):
    assert exclusion_fixture(tmp_path,monkeypatch,'alpha_equal')()['overlap_matches']==0
