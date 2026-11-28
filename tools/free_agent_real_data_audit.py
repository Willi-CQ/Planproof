"""Independent read-only audit of external SFT prompts and split archives."""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile


def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def benchmark_decoded_hash(image):
    """Exact qualification.records convention: size tuple then RGB pixels."""
    return hashlib.sha256(str(image.size).encode()+image.convert('RGB').tobytes()).hexdigest()


def decoded_fingerprints(image):
    pixels=image.convert('RGB').tobytes()
    return {hashlib.sha256(str(image.size).encode()+pixels).hexdigest(),
            hashlib.sha256(pixels).hexdigest(),
            hashlib.sha256(str((image.height,image.width,3)).encode()+pixels).hexdigest()}


CAD_RASTER_POLICY = 'white-alpha-before-resize-v1'


def visible_rgb(image):
    """Flatten the visible image onto white, including PNG palette/color keys."""
    from PIL import Image
    if not ({'A', 'a'} & set(image.getbands()) or 'transparency' in image.info):
        return image.convert('RGB')
    rgba = image.convert('RGBA')
    page = Image.new('RGB', rgba.size, 'white')
    page.paste(rgba, mask=rgba.getchannel('A'))
    return page


def prepare_cad_pixels(image):
    """Return the visible, resized PNG and exclusion aliases for both raster policies."""
    visible = visible_rgb(image)
    variants = [visible]
    if 'transparency' in image.info or {'A', 'a'} & set(image.getbands()):
        variants.append(image.convert('RGB'))
    decoded, encoded = set(), set()
    for index, rgb in enumerate(variants):
        decoded.update(decoded_fingerprints(rgb))
        original_size = rgb.size
        rgb.thumbnail((960, 960))
        if rgb.size != original_size:
            decoded.update(decoded_fingerprints(rgb))
        output = io.BytesIO()
        rgb.save(output, format='PNG', optimize=False)
        raw = output.getvalue()
        encoded.add(hashlib.sha256(raw).hexdigest())
        if index == 0:
            visible_png = raw
    return visible_png, decoded, encoded


def inspect_exclusions(prompt_root, package_root, packages, exclusion_path, original_cad_archive):
    """Read-only original and delivered-image checks against public exclusions.

    Generation source4fc used an old raw-RGB convention; this additional final
    gate checks the actual benchmark convention and native pre-resize CAD pixels.
    """
    from PIL import Image
    prompt_root,package_root=Path(prompt_root),Path(package_root)
    excluded=json.loads(Path(exclusion_path).read_text(encoding='utf-8-sig'))
    if excluded.get('schema')!='planproof-qualification-exclusions-v1':
        raise ValueError('Wrong exclusion metadata protocol')
    groups=set(excluded['group_ids'])
    source_hashes=set(excluded['source_sha256'])
    decoded_hashes=set(excluded['decoded_sha256'])
    sources={}
    matches=[]
    for split in ('train','validation','test'):
        with (prompt_root/'qa'/f'{split}.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                sources[row['source_id']]=row['provenance']
                if row['source_id'] in groups or row['group_id'] in groups:
                    matches.append({'source_id':row['source_id'],'reason':'excluded_source_group'})
    delivered=0
    native_bindings={}
    delivered_cad={}
    for split,p in packages.items():
        with tarfile.open(package_root/p['path'],'r:gz') as archive:
            for member in archive:
                if member.name.startswith(f'images/{split}/') and member.name.endswith('.png'):
                    raw=archive.extractfile(member).read()
                    with Image.open(io.BytesIO(raw)) as image:
                        decoded=decoded_fingerprints(image)
                        filename=PurePosixPath(member.name).name
                        if filename.startswith('floorplancad-'):
                            delivered_cad[filename.removeprefix('floorplancad-')]=benchmark_decoded_hash(visible_rgb(image))
                    if hashlib.sha256(raw).hexdigest() in source_hashes or decoded & decoded_hashes:
                        matches.append({'image':member.name,'reason':'excluded_delivered_pixels_or_file'})
                    delivered+=1
                elif member.name.startswith(f'source_annotations/{split}/floorplancad-'):
                    annotation=json.load(archive.extractfile(member))
                    native_bindings[annotation['source_id'].split(':',1)[1]+'.png']=(annotation['source_png_sha256'],annotation.get('raster_policy'))
    expected_archive='02502270b69bab90b67c1a3c45e89afd31733cafe61a6389054a5d9d3122b8ef'
    if file_sha(original_cad_archive)!=expected_archive:
        raise ValueError('Native original CAD archive binding changed')
    native_seen=set()
    with tarfile.open(original_cad_archive,'r|xz') as archive:
        for member in archive:
            name=PurePosixPath(member.name)
            if len(name.parts)!=1 or name.name not in native_bindings:
                continue
            raw=archive.extractfile(member).read()
            source_hash, policy = native_bindings[name.name]
            if hashlib.sha256(raw).hexdigest()!=source_hash:
                raise ValueError('Delivered annotation bound to wrong original CAD PNG')
            with Image.open(io.BytesIO(raw)) as image:
                visible_png, decoded, encoded = prepare_cad_pixels(image)
            if policy is not None:
                with Image.open(io.BytesIO(visible_png)) as expected:
                    if policy!=CAD_RASTER_POLICY or delivered_cad.get(name.name)!=benchmark_decoded_hash(expected):
                        raise ValueError('Delivered CAD raster differs from registered rendering of original')
            if source_hash in source_hashes or encoded & source_hashes or decoded & decoded_hashes:
                matches.append({'source_id':'floorplancad:'+Path(member.name).stem,'reason':'excluded_original_CAD_pixels_or_file'})
            native_seen.add(name.name)
    if native_seen!=set(native_bindings):
        raise ValueError('Original CAD image verification incomplete')
    if {'floorplancad:'+Path(n).stem for n in native_seen}!={k for k,v in sources.items() if v['dataset']=='FloorPlanCAD'}:
        raise ValueError('Native CAD verification does not cover the admitted source cohort')
    result={'status':'passed' if not matches else 'failed','source_plans':len(sources),
            'delivered_images_checked':delivered,'native_CAD_images_checked':len(native_seen),
            'exclusion_manifest_sha256':file_sha(exclusion_path),'overlap_matches':len(matches),
            'matches':matches[:100],'decoded_conventions':['sha256(str(PIL.size)+RGB)','legacy sha256(RGB)','legacy sha256(str(H,W,3)+RGB)'],
            'CAD_raster_policies_checked':['legacy_drop_alpha',CAD_RASTER_POLICY],
            'original_pixels_checked_before_resize':True,'semantic_cross_source_overlap_not_proven_absent':True}
    if matches:
        raise ValueError('Excluded evaluation source overlap detected: '+canonical(result))
    return result


def inspect_shard(path, split, package):
    """Verify physical split isolation, member hashes and shard manifest binding."""
    if file_sha(path)!=package['sha256']:
        raise ValueError('Package hash mismatch')
    with tarfile.open(path,'r:gz') as archive:
        members=archive.getmembers()
        names=[m.name for m in members]
        if len(names)!=len(set(names)) or 'manifest.json' not in names:
            raise ValueError('Missing manifest or repeated archive path')
        for member in members:
            name=member.name
            if not member.isfile() or PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts or '\\' in name:
                raise ValueError('Unsafe archive member')
            allowed=name in ('manifest.json','contracts.json',f'qa/{split}.jsonl',f'vision/{split}.jsonl',f'router/{split}.jsonl')
            if not allowed and not name.startswith(('licenses/',f'images/{split}/',f'source_annotations/{split}/')):
                raise ValueError('Other split or unexpected file in shard')
        raw=archive.extractfile('manifest.json').read()
        if hashlib.sha256(raw).hexdigest()!=package['manifest_sha256']:
            raise ValueError('Shard manifest binding mismatch')
        manifest=json.loads(raw)
        if manifest['shard_split']!=split or manifest['other_split_images_or_answers_included']:
            raise ValueError('Wrong shard scope')
        if set(names)!={'manifest.json',*manifest['files']}:
            raise ValueError('Archive contains unlisted or missing files')
        for name,expected in manifest['files'].items():
            h=hashlib.sha256()
            with archive.extractfile(name) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):
                    h.update(chunk)
            if h.hexdigest()!=expected:
                raise ValueError('Packaged file bytes mismatch')
    return {'status':'passed','split':split,'members':len(names),'other_split_files':0,
            'all_member_hashes_verified':True,'package_sha256':package['sha256']}


def inspect_prompts(root):
    """Reconstruct public messages from questions, never from answer fields."""
    root=Path(root)
    contract=json.loads((root/'contracts.json').read_text())
    totals=Counter()
    distributions=Counter()
    examples={}
    all_router_prompts=set()
    for split in ('train','validation','test'):
        qa={}
        with (root/'qa'/f'{split}.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                qa[row['id']]=row
                dataset=row['provenance']['dataset']
                distributions[f'{split}/{dataset}/{row["task"]}/{row["language"]}']+=1
                if row['task']=='count':
                    totals[f'{split}/zero_counts' if row['target']['value']==0 else f'{split}/positive_counts']+=1
                if split=='train' and dataset not in examples:
                    examples[dataset]={'id':row['id'],'question':row['question'],'target':row['target'],
                                       'source_id':row['source_id'],'image':row['images'][0]}
        vision_ids=set()
        with (root/'vision'/f'{split}.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                source=qa[row['id']]
                proof=source['provenance']
                expected=[{'role':'system','content':'Return one JSON object only, without Markdown. Normative output schema: '+canonical(contract['vision_target_schema'])},
                    {'role':'user','content':[{'type':'image'},{'type':'text','text':source['question']+'\n'+canonical({
                        'image_size':proof['image_size'],'coordinate_frame':'image_normalized_0_1000','coverage':proof['coverage']})}]},
                    {'role':'assistant','content':canonical(source['target'])}]
                if row['messages']!=expected or row['images']!=source['images']:
                    raise ValueError('Vision public prompt, target or image mismatch')
                if row['id'] in vision_ids:
                    raise ValueError('Repeated vision question')
                vision_ids.add(row['id'])
                totals[f'vision/{split}']+=1
        if vision_ids!=set(qa):
            raise ValueError('Missing vision questions')
        with (root/'router'/f'{split}.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                source=qa[row['id']]
                proof=source['provenance']
                assert_blind_classification(source,row)
                expected=[{'role':'system','content':'Choose the next observable DrawingAgent program. No Markdown. Output schema: '+canonical(contract['router_target_schema'])+
                           '\nAvailable tool parameter schemas: '+canonical(contract['tools'])},
                    {'role':'user','content':canonical({'question':source['question'],'source_kind':proof['source_kind'],
                        'metric_scale_available':False,'native_text_available':False,'region':source['query_region']})}]
                if row['prompt']!=expected or row['completion']!=[{'role':'assistant','content':canonical(row['target'])}]:
                    raise ValueError('Router public prompt or exact assistant mismatch')
                key=canonical(row['prompt'])
                if key in all_router_prompts:
                    raise ValueError('Router prompt repeated across corpus')
                all_router_prompts.add(key)
                totals[f'router/{split}']+=1
        totals[f'qa/{split}']=len(qa)
    return {'status':'passed','counts':dict(totals),'qa_distribution':dict(distributions),
            'actual_training_examples':examples,'all_public_prompts_reconstructed_without_answer_fields':True,
            'all_vision_images_match_canonical_sources':True,'router_prompt_duplicates':0,
            'models_loaded':False,'training_performed':False,'qualified':False}


def assert_blind_classification(source, router):
    if source['task']=='classify' and router['target']['scope'].get('category')!='object':
        raise ValueError('Text-only identification route contains a hidden visual class')
