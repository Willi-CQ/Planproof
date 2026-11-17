"""Small explicit offline language grammar; unsupported intent stays unresolved.

No quantities are inferred here. Every accepted question becomes the same typed
program used by the hosted compiler, with literal source labels/scope IDs.
"""
import re
import unicodedata

from scene_planner import CLASSES,known_form
from scene_query import QueryPlan

NOUNS={**CLASSES,
       'fenster':'window','türen':'door','toiletten':'toilet','wc-becken':'toilet','waschbecken':'sink','duschen':'shower','badewannen':'bathtub',
       'schlafzimmer':'bedroom','saunen':'sauna','küchen':'kitchen','badezimmer':'bathroom','balkone':'balcony',
       'ikkunaa':'window','ovea':'door','wc-istuinta':'toilet','pesuallasta':'sink','suihkua':'shower','kylpyammetta':'bathtub',
       'makuuhuonetta':'bedroom','saunaa':'sauna','keittiötä':'kitchen','kylpyhuonetta':'bathroom','parveketta':'balcony',
       'fenêtres':'window','portes':'door','toilettes':'toilet','lavabos':'sink','douches':'shower','baignoires':'bathtub',
       'chambres':'bedroom','saunas':'sauna','cuisines':'kitchen','salles de bains':'bathroom','balcons':'balcony'}
NOUN='(?:'+'|'.join(re.escape(n) for n in sorted(NOUNS,key=len,reverse=True))+')'
ROOM_NUMBER=r'[a-z]?\d+(?:\.\d+)?'


def query(operation,category,**selection):
    return {'operation':operation,'selection':{'category':category,**selection}}


def count(category,within=None):
    selection={} if within is None else {'within':within}
    return QueryPlan.model_validate({'queries':{'q':query('count',category,**selection)},'unit':'count'})


def apartment(scene,identifier):
    found=[]
    for obj in scene.objects:
        if obj.category!='apartment':
            continue
        label=unicodedata.normalize('NFKC',obj.label).casefold().strip()
        if label==identifier or re.fullmatch(r'(?:whg|app|wohnung|apartment)\.?\s*'+re.escape(identifier),label):
            found.append(obj.id)
    return found[0] if len(found)==1 else None


def local_plan(question,scene,unit=None):
    from scene_intent import count_plan,source_value_plan
    interpreted=count_plan(question,scene,unit) or source_value_plan(question,scene,unit)
    if interpreted is not None:
        return interpreted
    direct=known_form(question,unit)
    if direct is not None:
        return direct
    text=unicodedata.normalize('NFKC',question).casefold().strip().rstrip('?.!')
    suffix=r'(?: (?:are (?:shown|drawn|visible|there)|are there))?(?: (?:in|on) (?:this|the) (?:floor plan|drawing|plan|page))?'
    match=re.fullmatch(r'(?:how many|count(?: all| the)?) ('+NOUN+r')'+suffix,text)
    if match and unit in (None,'count','items','doors','windows'):
        return count(NOUNS[match[1]])
    patterns=[
        r'wie viele ('+NOUN+r')(?: sind)?(?: (?:auf|in) (?:diesem|dem) (?:grundriss|plan|zeichnung))?(?: (?:dargestellt|eingezeichnet|gezeichnet))?',
        r'kuinka monta ('+NOUN+r')(?: pohjapiirustukseen on piirretty| pohjapiirustuksessa on| on pohjapiirustuksessa)?',
        r'combien de ('+NOUN+r')(?: sont)?(?: (?:dessinés|dessinées|représentés|représentées))?(?: sur ce (?:plan|plan d’étage|plan d\'étage))?',
    ]
    if unit in (None,'count','items'):
        for pattern in patterns:
            match=re.fullmatch(pattern,text)
            if match:
                return count(NOUNS[match[1]])
    scoped=re.fullmatch(r'how many ('+NOUN+r') (?:are |are drawn |are shown )?in apartment ([a-z0-9]+)',text)
    if scoped and unit in (None,'count','items'):
        scope=apartment(scene,scoped[2])
        return count(NOUNS[scoped[1]],scope) if scope else None
    combined=re.fullmatch(r'(?:how many|count(?: all| the)?) ('+NOUN+r') and ('+NOUN+r')'+suffix,text)
    compared=re.fullmatch(r'how many more ('+NOUN+r') than ('+NOUN+r')'+suffix,text)
    if unit in (None,'count','items') and (combined or compared):
        match=combined or compared
        first,second=NOUNS[match[1]],NOUNS[match[2]]
        if first==second:
            return None
        if compared:
            q=query('compare',first)
            q['other']={'category':second}
            return QueryPlan.model_validate({'queries':{'q':q},'unit':'count'})
        return QueryPlan.model_validate({'queries':{'a':query('count',first),'b':query('count',second)},'formula':'a+b','unit':'count'})
    patterns=[
        r'(?:what is the (?:net |printed |floor )?area of|area of) (?:room|raum) ('+ROOM_NUMBER+r')(?:\s*\([«"\']?([^()«»"\']+)[»"\']?\))?(?: (?:in|into) (m2|ft2))?',
        r'wie (?:gross|groß) ist die (?:nettofläche|nettoflaeche|fläche|flaeche) (?:von|des) (?:raum(?:s)?|zimmer(?:s)?) ('+ROOM_NUMBER+r')(?:\s*\([«"\']?([^()«»"\']+)[»"\']?\))?(?: in (m2|ft2))?',
        r'quelle est la (?:surface|superficie)(?: nette)? de la (?:pièce|piece) ('+ROOM_NUMBER+r')(?:\s*\([«"\']?([^()«»"\']+)[»"\']?\))?(?: en (m2|ft2))?',
    ]
    for pattern in patterns:
        match=re.fullmatch(pattern,text)
        if not match:
            continue
        target=match[3] or unicodedata.normalize('NFKC',unit or 'm2')
        if target not in ('m2','ft2'):
            return None
        selection={'number':match[1]}
        if match[2]:
            selection['label']=match[2].strip()
        q=query('sum','room',**selection)
        q['quantity']='m2'
        return QueryPlan.model_validate({'queries':{'q':q},'unit':target})
    return None
