"""Source-bound user corrections create atomic revisions; no model calls."""
from pydantic import Field

from scene_contracts import Coverage, DrawingScene, Fact, Strict


class SceneEdit(Strict):
    expected_revision: int = Field(ge=1)
    remove_ids: list[str] = Field(default_factory=list,max_length=1000)
    upsert: list[Fact] = Field(default_factory=list,max_length=1000)
    confirm_complete_categories: list[str] = Field(default_factory=list,max_length=20)
    note: str = Field(min_length=1,max_length=500)


def correct(store,scene,edit):
    edit=SceneEdit.model_validate(edit if isinstance(edit,dict) else edit.model_dump())
    from scene_store import RevisionConflict
    if edit.expected_revision!=scene.revision:
        raise RevisionConflict('Correction was prepared against another scene revision')
    by_id={o.id:o for o in scene.objects}
    if not set(edit.remove_ids)<=by_id.keys() or 'page' in edit.remove_ids:
        raise ValueError('Correction references unknown objects or deletes page identity')
    if any(o.id=='page' for o in edit.upsert):
        raise ValueError('Page identity cannot be overwritten')
    revised=scene.model_copy(deep=True)
    revised.revision+=1
    upsert=[]
    for obj in edit.upsert:
        obj=obj.model_copy(deep=True)
        obj.method='user'
        obj.reader='user-correction'
        obj.confidence=None
        obj.attributes['correction_note']=edit.note
        obj.attributes.pop('evidence_invalidated',None)
        obj.evidence_ids=list(dict.fromkeys([*obj.evidence_ids,'page']))
        upsert.append(obj)
    changed={o.id for o in upsert}|set(edit.remove_ids)
    revised.objects=[o for o in revised.objects if o.id not in changed]+upsert
    # A corrected source anchor cannot leave a dependent measurement/label or
    # containment assertion looking current. Require explicit repair of derived
    # facts instead of silently reusing their old quantities.
    invalidated=set()
    while True:
        previous=len(invalidated)
        for obj in revised.objects:
            if obj.id in changed:
                continue
            if set(obj.evidence_ids)&(changed|invalidated):
                obj.attributes['evidence_invalidated']=True
                obj.quantities={}
                invalidated.add(obj.id)
            if obj.parent in changed|invalidated:
                obj.parent=None
                obj.attributes['membership_unresolved']=True
                invalidated.add(obj.id)
        if len(invalidated)==previous:
            break
    affected={o.category for o in revised.objects if o.id in invalidated}
    for coverage in revised.coverage:
        if coverage.category in affected:
            coverage.status='partial'
            coverage.reason='A source correction invalidated dependent facts; repair them before an aggregate answer'
    # Deletions cannot silently re-parent children or erase evidence dependencies.
    revised=DrawingScene.model_validate(revised.model_dump())
    reviewed=set(edit.confirm_complete_categories)
    if reviewed&affected:
        raise ValueError('Repair dependent facts before confirming their category complete')
    revised.coverage=[c for c in revised.coverage if c.category not in reviewed]+[
        Coverage(category=c,status='searched',reader='user-correction',reason=edit.note) for c in sorted(reviewed)]
    return store.save(revised,expected_revision=edit.expected_revision)
