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
