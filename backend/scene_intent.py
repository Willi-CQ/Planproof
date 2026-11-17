"""Conservative question semantics shared by rules and model-output guards.

Matching consumes the complete supported request; unfamiliar modifiers remain
unresolved. Quantities are never inferred from language or model confidence.
"""
import re
import unicodedata

from scene_query import QueryPlan


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC',str(text)).casefold().replace('’',"'").split()).strip(' ?!.')


ALIASES={
    'window':('windows','window','fenster','ikkunaa','ikkunat','fenêtres','fenetre','fenêtre'),
    'door':('doors','door','türen','tuer','tür','ovea','ovet','portes','porte'),
    'toilet':('toilet bowls','toilet bowl','wc seats','wc seat','toilets','toilet','toiletten','wc-becken','wc-istuinta','toilettes'),
    'sink':('wash basins','washbasins','wash basin','sinks','sink','waschbecken','pesuallasta','lavabos','lavabo'),
    'shower':('showers','shower','duschen','suihkua','douches','douche'),
    'bathtub':('bathtubs','bathtub','baths','badewannen','kylpyammetta','baignoires','baignoire'),
    'bedroom':('bedrooms','bedroom','schlafzimmer','makuuhuonetta','chambres','chambre'),
    'sauna':('saunas','sauna','saunen','saunaa'),
    'kitchen':('kitchens','kitchen','kitchenettes','küchen','küche','keittiötä','cuisines','cuisine'),
    'bathroom':('bathrooms','bathroom','washrooms','washroom','badezimmer','kylpyhuonetta','salles de bains','salle de bains'),
    'wc_room':('separate wc rooms','wc rooms','wc room','toilet rooms','wc-tila','separate toilettenräume'),
    'balcony':('balconies','balcony','balkone','balkon','parveketta','balcons','balcon'),
    'room':('rooms','room','räume','räume','zimmer','huonetta','pièces','pièce'),
    'apartment':('residential units','apartments','apartment','flats','wohnungen','wohnung','asuntoa','appartements'),
    'stairs':('stairs','staircases','treppen','portaita','escaliers'),
}
REVERSE={alias:category for category,aliases in ALIASES.items() for alias in aliases}
NOUN=re.compile(r'(?<![\w])(?:'+'|'.join(re.escape(a) for a in sorted(REVERSE,key=len,reverse=True))+r')(?![\w])')
COUNT_START=re.compile(r'^(?:how many|count(?: all| the)?|number of|wie viele|zähle(?: alle)?|kuinka monta|laske|combien de)\s+')
EXCLUSION=re.compile(r'\b(?:excluding|except|not counting|without|ohne|ausgenommen|sans|hors|lukuun ottamatta)\b')
SCOPE_WORDS=re.compile(r'\b(?:apartment|wohnung|appartement|room|raum|pièce|huone|floor|storey|étage|geschoss)\s+(?:[a-z]?\d|["\'])|\b(?:in|inside|within|dans|im|in der)\s+(?:the\s+)?(?:room|raum|pièce|huone|apartment|wohnung|kitchen|bedroom|bathroom)\b')
UNRESOLVED_CONDITION=re.compile(
    r'\b(?:that|which|whose|with|where|facing|face|north|south|east|west|only|fewer|less|more|than|versus|vs|compare|labelled|labeled|named|called|group|zone|wing|section|level|between|before|after|above|below|under|over|near|next|except|other|at least|at most|größer|kleiner|weniger|mehr|als|mit|nur|gruppe|bereich|qui|que|dont|avec|seulement|moins|plus|groupe|zone|vain|jotka|joissa|joiden|enemmän|vähemmän|ryhmä)\b')
SAFE_TAIL=re.compile(r'^(?:(?:are|is|there|shown|drawn|visible|depicted|on|in|this|the|floor|plan|floorplan|drawing|page|sind|auf|diesem|dem|grundriss|dargestellt|eingezeichnet|gezeichnet|pohjapiirustukseen|pohjapiirustuksessa|on|piirretty|sont|dessinés|dessinées|représentés|représentées|sur|ce|d\'étage|y|a-t-il)\s*)*$')


def scope_id(scene,kind,identifier):
    identifier=normalize(identifier).strip('"\'«»')
    candidates=[]
    for obj in scene.objects:
        if obj.category!=kind:
            continue
        labels={normalize(obj.number),normalize(obj.label),normalize(obj.id)}
        labels|={re.sub(r'^(?:whg|wohnung|apartment|appartement)\.?\s*','',value) for value in labels}
        if identifier in labels:
            candidates.append(obj.id)
    return candidates[0] if len(candidates)==1 else None


def remove_scope(body,scene):
    pattern=r'\b(?:in|inside|within|dans|im|in der)\s+(?:the\s+)?(apartment|wohnung|appartement|room|raum|pièce|huone)\s+([a-z]?\d+(?:\.\d+)?|["\'][^"\']+["\'])'
    matches=list(re.finditer(pattern,body))
    if not matches:
        return body,None,True
    if len(matches)!=1:
        return body,None,False
    found=matches[0]
    category='apartment' if found[1] in ('apartment','wohnung','appartement') else 'room'
    identifier=scope_id(scene,category,found[2])
    return body[:found.start()]+body[found.end():],identifier,identifier is not None


def benign_parenthetical(content,category):
    content=normalize(content)
    definitions={
        'toilet':{'wc seats','wc seat','wc','toilets','toilet bowls'},
        'apartment':{'residential units','flats'},
        'bathroom':{'e.g. kh, kph, ph, pesuh, sh'},
        'kitchen':{'including kitchenettes, open kitchens and utility kitchens'},
        'door':{'doorways fitted with a door leaf'},
    }
    return content in definitions.get(category,set())


def count_plan(question,scene,unit=None):
    text=normalize(question)
    prefix=COUNT_START.match(text)
    if not prefix or unit not in (None,'count','items','doors','windows'):
        return None
    body=text[prefix.end():]
    # Preserve old comparison meaning rather than summing both named classes.
    comparison=re.match(r'more (.+?) than (.+)',body)
    if comparison:
        first=count_plan('count '+comparison[1],scene,'count')
        second=count_plan('count '+comparison[2],scene,'count')
        if first and second and len(first.queries)==len(second.queries)==1:
            a=next(iter(first.queries.values())).selection
            b=next(iter(second.queries.values())).selection
            return QueryPlan.model_validate({'queries':{'q':{'operation':'compare','selection':a.model_dump(),'other':b.model_dump()}},'unit':'count','interpretation':'rule:count-comparison'})
        return None
    parts=EXCLUSION.split(body)
    if len(parts)>2:
        return None
    body=parts[0]
    excluded=parts[1].strip() if len(parts)==2 else None
    body,within,resolved=remove_scope(body,scene)
    if not resolved:
        return None
    matches=list(NOUN.finditer(body))
    if not matches:
        return None
    category=REVERSE[matches[0][0]]
    # Parentheses only disappear when they restate a documented category meaning.
    for parenthesis in list(re.finditer(r'\(([^()]*)\)',body))[::-1]:
        if not benign_parenthetical(parenthesis[1],category):
            return None
        body=body[:parenthesis.start()]+body[parenthesis.end():]
    # A room label is a literal source constraint, not a classifier synonym.
    label=None
    labelled=re.search(r'\b(?:labelled|labeled|named|called|beschriftet|nommées?|appelées?)\s+["\']([^"\']+)["\']',body)
    if labelled:
        if category!='room':
            return None
        label=labelled[1]
        body=body[:labelled.start()]+body[labelled.end():]
    matches=list(NOUN.finditer(body))
    # Two recognized nouns are a union only when explicitly coordinated. The
    # preposition in "doors in the kitchen" cannot become door+kitchen counts.
    for left,right in zip(matches,matches[1:]):
        connector=body[left.end():right.start()].strip()
        if connector not in ('and','or','und','oder','ja','tai','et','ou',',','&','/'):
            return None
    categories=list(dict.fromkeys(REVERSE[m[0]] for m in matches))
    remainder=NOUN.sub(' ',body)
    # Only explicit conjunctions and harmless rendering words may remain.
    remainder=re.sub(r'\b(?:and|or|und|oder|ja|tai|et|ou)\b|[,&/]',' ',remainder)
    if not SAFE_TAIL.fullmatch(' '.join(remainder.split())):
        return None
    exclusion_scopes=[]
    if excluded:
        # Bathroom and separate WC room are disjoint ontology categories. Preserve
        # this explicitly recognized definition, never a generic dropped exclusion.
        if not (categories==['bathroom'] and re.fullmatch(r'(?:separate )?wc rooms?(?: on this (?:floor )?plan)?',excluded)):
            excluded_body,excluded_scope,resolved=remove_scope(excluded,scene)
            if not resolved or not excluded_scope or not SAFE_TAIL.fullmatch(excluded_body.strip()):
                return None
            exclusion_scopes=[excluded_scope]
    if any(category=='room' for category in categories) and len(categories)>1:
        return None  # room classes overlap: adding them could double count.
    queries={}
    for index,target in enumerate(categories):
        selection={'category':target}
        if within:
            selection['within']=within
        if label:
            selection['label']=label
        if exclusion_scopes:
            selection['exclude_within']=exclusion_scopes
        queries[f'q{index}']={'operation':'count','selection':selection}
    return QueryPlan.model_validate({'queries':queries,'formula':'+'.join(queries) if len(queries)>1 else None,'unit':'count','interpretation':'rule:complete-count-intent'})


def source_value_plan(question,scene,unit=None):
    text=normalize(question)
    number=r'([a-z]?\d+(?:\.\d+)?[a-z]?)'
    label=r'(?:\s*\([«"\']?([^()«»"\']+)[»"\']?\))?'
    patterns=[
        (r'(?:what is the |give the )?(?:net |printed |floor )?area of (?:room|raum) '+number+label+r'(?: (?:in|into) (m2|ft2))?','m2'),
        (r'wie (?:gross|groß) ist die (?:nettofläche|nettoflaeche|fläche|flaeche) (?:von|des) (?:raum(?:s)?|zimmer(?:s)?) '+number+label+r'(?: in (m2|ft2))?','m2'),
        (r'quelle est la (?:surface|superficie)(?: nette)? de la (?:pièce|piece) '+number+label+r'(?: en (m2|ft2))?','m2'),
        (r'mikä on huoneen '+number+label+r' (?:pinta-ala|ala)(?: (m2|ft2))?','m2'),
        (r'(?:what is the |give the )?(?:printed )?length of (?:room|raum) '+number+label+r'(?: (?:in|into) (m|ft))?','m'),
    ]
    for pattern,quantity in patterns:
        match=re.fullmatch(pattern,text)
        if not match:
            continue
        output=match[3] or normalize(unit or quantity)
        if output not in ({'m2','ft2'} if quantity=='m2' else {'m','ft'}):
            return None
        selection={'category':'room','number':match[1]}
        if match[2]:
            selection['label']=match[2].strip()
        return QueryPlan.model_validate({'queries':{'q':{'operation':'sum','selection':selection,'quantity':quantity}},
                                         'unit':output,'interpretation':'rule:source-quantity'})
    printed=re.fullmatch(r'(?:what is the (?:printed )?|give the )(name|label|number) of room '+number,text)
    if printed and unit in (None,'text'):
        return QueryPlan.model_validate({'queries':{'q':{'operation':'select','selection':{'category':'room','number':printed[2]},
                                                        'text_field':'number' if printed[1]=='number' else 'label'}},
                                         'unit':'text','interpretation':'rule:printed-room-field'})
    return None


def guard_plan(question,scene,plan,unit=None):
    """Reject known semantic mismatches; schema validity alone is insufficient."""
    plan=QueryPlan.model_validate(plan.model_dump() if isinstance(plan,QueryPlan) else plan)
    normalized=normalize(question)
    if plan.unit=='count':
        # These conditions require explicit source predicates which this compact
        # adapter does not implement. Reject in every wording, not only how-many.
        unresolved=EXCLUSION.search(normalized) or SCOPE_WORDS.search(normalized) or UNRESOLVED_CONDITION.search(normalized) or re.search(
            r'\b(?:main|entrance|front|leaf|leaves|largest|smallest|upstairs|downstairs|outdoor|indoor|fire doors|external|internal|red|blue|green|wide|narrow|at least|at most|wider|taller|higher|lower|entire building|whole building|entire project|whole project)\b',normalized)
        independent=count_plan(question,scene,unit)
        if unresolved and independent is None:
            raise ValueError('Unresolved conditions cannot become a whole-page count')
        if independent is None:
            # The local model may recognize harmless paraphrases, but a list of
            # known danger words cannot establish the absence of OTHER modifiers.
            # Consume explicit target nouns, then allow only bounded request words.
            # Unknown material/orientation/condition words must not disappear.
            targets={q.selection.category for q in plan.queries.values()}
            named={REVERSE[m[0]] for m in NOUN.finditer(normalized)}
            remainder=NOUN.sub(' ',normalized)
            if 'floor' in targets and re.search(r'\b(?:floors|storeys?|kerrosta|geschosse)\b',remainder):
                named.add('floor')
                remainder=re.sub(r'\b(?:floors|storeys?|kerrosta|geschosse)\b',' ',remainder)
            harmless=set(('how many count all the number of total please tell me give could you provide '
                          'what is are there shown drawn visible depicted on in this floor plan floorplan drawing page '
                          'and or und oder ja tai et ou '
                          'wie viele zähle alle sind auf diesem dem grundriss dargestellt eingezeichnet gezeichnet '
                          'kuinka monta laske pohjapiirustukseen pohjapiirustuksessa on piirretty '
                          'combien de sont dessinés dessinées représentés représentées sur ce').split())
            words=re.findall(r"[^\W_]+(?:['’][^\W_]+)?",remainder,flags=re.UNICODE)
            if named!=targets or any(word not in harmless for word in words):
                raise ValueError('Unrecognized target or modifier cannot be dropped by the local compiler')
    if unit in ('m²','m2','ft²','ft2','m','ft','text'):
        requested={'m²':'m2','ft²':'ft2'}.get(unit,unit)
        if plan.unit!=requested:
            raise ValueError('Compiler changed requested unit')
    if COUNT_START.match(normalized):
        if plan.unit!='count':
            raise ValueError('Compiler changed requested answer type')
        independent=count_plan(question,scene,unit)
        if independent:
            def meaning(candidate):
                renamed={name:f'q{i}' for i,name in enumerate(candidate.queries)}
                formula=re.sub(r'\b[a-z][a-z0-9_]*\b',lambda m:renamed.get(m[0],m[0]),candidate.formula or '')
                return ([q.model_dump() for q in candidate.queries.values()],formula,candidate.unit)
            if meaning(independent)!=meaning(plan):
                raise ValueError('Compiler changed recognized count meaning')
        elif EXCLUSION.search(normalized) or SCOPE_WORDS.search(normalized):
            raise ValueError('Unresolved scope or exclusion cannot become a whole-page count')
        elif re.search(r'\b(?:main|entrance|front|leaf|leaves|largest|smallest|upstairs|downstairs|outdoor|indoor|balcony doors|fire doors|external|internal)\b',normalized):
            raise ValueError('Unresolved qualifier cannot become a whole-page count')
    for query in plan.queries.values():
        for selection in (query.selection,query.other):
            if selection is None:
                continue
            if selection.label is not None and normalize(selection.label) not in normalized:
                raise ValueError('Compiler invented a literal source label')
            if selection.number is not None and normalize(selection.number) not in normalized:
                raise ValueError('Compiler invented a literal source number')
    return plan
