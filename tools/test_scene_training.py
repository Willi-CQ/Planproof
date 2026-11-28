import pytest

from tools.scene_training import annotations, classify, transform


def test_cubicasa_pixels_ignore_stale_viewport_and_honor_nested_transforms(tmp_path):
    svg=tmp_path/'model.svg'
    svg.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 500"><g transform="translate(10,20)"><g class="Door Swing"><polygon points="0,0 20,0 20,10 0,10"/></g></g></svg>')
    rows=annotations(svg,(100,100))
    assert rows[0]['bbox']==pytest.approx([.1,.2,.3,.3])


def test_unknown_transform_and_odd_polygon_rejected(tmp_path):
    with pytest.raises(ValueError):
        transform('skewX(20)')
    svg=tmp_path/'model.svg'
    svg.write_text('<svg viewBox="0 0 100 100"><g class="Window"><polygon points="0 0 10"/></g></svg>')
    with pytest.raises(ValueError):
        annotations(svg,(100,100))


def test_furniture_and_room_classes_are_not_conflated():
    assert classify({'FixedFurniture','Toilet'})=='toilet'
    assert classify({'Space','Toilet'})=='wc_room'
    assert classify({'Space','Bath','Shower'})=='bathroom'
    assert classify({'TextLabel','Window'})=='window'  # only polygons are eligible
    assert classify({'Floor'}) is None


def test_export_parity_requires_distinct_reference_boxes():
    import importlib.util
    from pathlib import Path
    import sys
    import numpy as np
    sys.path.insert(0,str(Path(__file__).parent))
    spec=importlib.util.spec_from_file_location('scene_export_tested',Path(__file__).with_name('scene_export.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    left=np.array([[0,0,10,10],[0,0,10,10]])
    right=np.array([[0,0,10,10],[20,20,30,30]])
    assert not module.boxes_match(left,right)
    assert module.boxes_match(right,right[::-1])


def test_resume_never_resets_original_time_allowance():
    from tools.resume_scene_training import remaining_seconds
    assert remaining_seconds(900,750,683.043)==150
    assert remaining_seconds(900,925,683.043)==0
    for values in [(900,600,683.043),(float('inf'),0,0),(900,float('nan'),0),(4501,0,0)]:
        with pytest.raises(ValueError):
            remaining_seconds(*values)
