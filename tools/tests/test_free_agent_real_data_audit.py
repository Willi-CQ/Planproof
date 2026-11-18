"""Negative fixture tests for the physical train/holdout archive boundary."""
import hashlib
import io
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
