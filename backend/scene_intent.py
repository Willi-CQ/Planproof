"""Conservative question semantics shared by rules and model-output guards.

Matching consumes the complete supported request; unfamiliar modifiers remain
unresolved. Quantities are never inferred from language or model confidence.
"""
import json
import math
import re
import unicodedata

from scene_query import MissingEvidence,QueryPlan


def normalize(text,preserve_quotes=False):
    text=unicodedata.normalize('NFKC',str(text)).casefold()
    if not preserve_quotes:
        text=text.replace('’',"'")
    return ' '.join(text.split()).strip(' ?!.')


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
    identifier=normalize(identifier)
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
    pattern=r'\b(?:in|inside|within|dans|im|in der)\s+(?:the\s+)?(apartment|wohnung|appartement|room|raum|pièce|huone)\s+'
    masked=mask_literals(body)
    if masked is None:
        return body,None,False
    matches=[match for match in re.finditer(pattern,body) if masked[match.start()]!=' ']
    if not matches:
        return body,None,True
    if len(matches)!=1:
        return body,None,False
    found=matches[0]
    category='apartment' if found[1] in ('apartment','wohnung','appartement') else 'room'
    remaining=body[found.end():]
    quoted=quoted_label(remaining)
    if quoted is not None:
        literal,tail=quoted
    else:
        numeric=re.match(r'[a-z]?\d+(?:\.\d+)?(?![\w.])',remaining)
        if numeric is None:
            return body,None,False
        literal,tail=numeric[0],remaining[numeric.end():]
    identifier=scope_id(scene,category,literal)
    return body[:found.start()]+' '+tail,identifier,identifier is not None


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


def quoted_label(text,with_end=False):
    """Consume one bounded literal, retaining internal apostrophes and spelling.

    Apostrophes between letters/digits belong to the label. Other quote marks
    must close the opener's matching bookend; nested/mixed quoting is refused.
    The unconsumed suffix remains subject to the complete question grammar.
    """
    pairs={'\"':'\"',"'":"'",'“':'”','‘':'’','«':'»','„':'“','‚':'‘'}
    if not text or text[0] not in pairs:
        return None
    closing=pairs[text[0]]
    quotes=set(pairs)|set(pairs.values())
    for index,char in enumerate(text[1:260],1):
        apostrophe=char in ("'",'’') and text[index-1].isalnum() and index+1<len(text) and text[index+1].isalnum()
        if apostrophe:
            continue
        if char==closing:
            label=text[1:index].strip()
            if not label or len(label)>256 or any(ord(c)<32 for c in label):
                return None
            result=(label,text[index+1:].strip())
            return (*result,index+1) if with_end else result
        if char in quotes or ord(char)<32:
            return None
    return None


def mask_literals(text):
    """Hide literal contents from scope/exclusion keywords, preserving offsets."""
    masked=list(text)
    index=0
    while index<len(text):
        char=text[index]
        internal=char in ("'",'’') and index>0 and text[index-1].isalnum() and index+1<len(text) and text[index+1].isalnum()
        if char in ('"',"'",'“','‘','«','„','‚') and not internal:
            quoted=quoted_label(text[index:],with_end=True)
            if quoted is None:
                return None
            end=index+quoted[2]
            masked[index:end]=' '*(end-index)
            index=end
        else:
            index+=1
    return ''.join(masked)


def parenthetical_label(text):
    text=text.strip()
    quoted=quoted_label(text)
    if quoted is not None:
        return quoted[0] if not quoted[1] else None
    if not text or len(text)>256 or any(ord(char)<32 for char in text):
        return None
    for index,char in enumerate(text):
        internal=char in ("'",'’') and index>0 and text[index-1].isalnum() and index+1<len(text) and text[index+1].isalnum()
        if char in ('"',"'",'“','”','‘','’','«','»','„','‚') and not internal:
            return None
    return text


def literal_room_count(question,unit=None):
    """A literal room-label predicate; never a synonym for a fixture class."""
    if unit not in (None,'count','items'):
        return None
    # Preserve source spelling, accents and apostrophes inside the quoted value.
    text=str(question).strip().rstrip(' ?!.')
    forms=(
        (r'(?:how many|count(?: all| the)?|number of) rooms? '
         r'(?:labelled|labeled|named|called|with the (?:label|designation))\s+',
         r'(?:(?:are|is) (?:there|shown|drawn|visible|depicted))?'
         r'(?: ?(?:on|in) (?:this|the) (?:floor(?: plan)?|floorplan|drawing|page|plan))?'),
        (r'(?:wie viele|zähle(?: alle)?) (?:räume|zimmer) '
         r'(?:mit der (?:bezeichnung|beschriftung)|beschriftet(?: mit)?|namens)\s+',
         r'(?:(?:gibt es|sind) ?)?(?:(?:in|auf) diesem (?:geschoss|grundriss))?'
         r'(?: (?:dargestellt|eingezeichnet|gezeichnet))?'),
        (r'combien de pièces (?:portant (?:la désignation|le nom)|nommées?|appelées?)\s+',
         r'(?:y a-t-il ?)?(?:(?:sur ce plan|à cet étage))?'
         r'(?: (?:dessinées|représentées))?'),
    )
    for prefix,tail in forms:
        found=re.match(prefix,text,re.I)
        if not found:
            continue
        quoted=quoted_label(text[found.end():])
        if quoted is None:
            return None
        label,suffix=quoted
        if not re.fullmatch(tail,' '.join(suffix.split()),re.I):
            return None
        return QueryPlan.model_validate({'queries':{'q0':{'operation':'count',
            'selection':{'category':'room','label':label}}},'unit':'count',
            'interpretation':'rule:literal-room-label'})
    return None


def count_plan(question,scene,unit=None):
    literal=literal_room_count(question,unit)
    if literal is not None:
        return literal
    text=normalize(question,preserve_quotes=True)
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
    masked=mask_literals(body)
    if masked is None:
        return None
    exclusions=list(EXCLUSION.finditer(masked))
    if len(exclusions)>1:
        return None
    excluded=body[exclusions[0].end():].strip() if exclusions else None
    body=body[:exclusions[0].start()] if exclusions else body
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
    if not SAFE_TAIL.fullmatch(normalize(remainder)):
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
        if exclusion_scopes:
            selection['exclude_within']=exclusion_scopes
        queries[f'q{index}']={'operation':'count','selection':selection}
    return QueryPlan.model_validate({'queries':queries,'formula':'+'.join(queries) if len(queries)>1 else None,'unit':'count','interpretation':'rule:complete-count-intent'})


REGION_REQUEST=re.compile(
    r'what (room number|number|text) is printed inside page region (\[[^\[\]]+\]) '
    r'\(normalized 0\.\.1000\)(?:\? return only the (number|text))?')
REGION_ROUNDING=0.005  # Half one authored 0.01 normalized-coordinate rounding step.


def region_request(question):
    """Parse only the declared selected-page format; no implicit coordinate units."""
    found=REGION_REQUEST.fullmatch(normalize(question))
    if not found:
        return None
    kind,raw,only=found.groups()
    if only and only!=('text' if kind=='text' else 'number'):
        return None
    try:
        box=json.loads(raw)
    except ValueError:
        return None
    if (not isinstance(box,list) or len(box)!=4
            or any(type(value) not in (int,float) or not math.isfinite(value) for value in box)
            or not 0<=box[0]<box[2]<=1000 or not 0<=box[1]<box[3]<=1000):
        return None
    return kind,box


def region_text_plan(question,scene,unit=None):
    """Read one visible source fact, never splice a cropped span or join guesses."""
    request=region_request(question)
    if request is None or scene is None or unit not in (None,'text'):
        return None
    kind,requested=request
    bounds=[max(0,requested[0]-REGION_ROUNDING),max(0,requested[1]-REGION_ROUNDING),
            min(1000,requested[2]+REGION_ROUNDING),min(1000,requested[3]+REGION_ROUNDING)]
    by_id={obj.id:obj for obj in scene.objects}
    def visible(obj):
        return (obj.category in ('text','text_word') and obj.method in ('printed','user')
                and not obj.attributes.get('evidence_invalidated') and not obj.attributes.get('ocr_proposal')
                and not obj.attributes.get('source_clipped') and not obj.attributes.get('text_truncated'))
    def contained(obj):
        box=[value*1000/(scene.width if index%2==0 else scene.height) for index,value in enumerate(obj.bbox)]
        return bounds[0]<=box[0] and bounds[1]<=box[1] and bounds[2]>=box[2] and bounds[3]>=box[3]
    recorded=[obj for obj in scene.objects if visible(obj) and contained(obj)]
    words=[obj for obj in recorded if obj.category=='text_word']
    spans=[obj for obj in recorded if obj.category=='text']
    candidates=(spans or words) if kind=='text' else (words or spans)
    if kind=='text' and spans:
        span_ids={obj.id for obj in spans}
        if any(not span_ids.intersection(word.evidence_ids) for word in words):
            return None  # Another partially enclosed source line also has text.
    if kind!='text':
        number=r'[a-z]?\d+(?:\.\d+)*[a-z]?' if kind=='room number' else r'[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)'
        candidates=[obj for obj in candidates if re.fullmatch(number,normalize(obj.label))]
    def is_measurement(obj):
        # A number immediately followed by a unit is not a room identifier. The
        # parent source span remains available even if that unit is outside ROI.
        values=[obj]
        values.extend(by_id[identifier] for identifier in obj.evidence_ids if identifier in by_id)
        token=re.escape(normalize(obj.label))
        return any(re.search(r'(?<![\w])'+token+r'\s*(?:m2|m3|ft2|ft3|sqm|cm|mm|m|ft|feet|%)(?![\w])',
                             normalize(source.label)) for source in values)
    if kind=='room number':
        candidates=[obj for obj in candidates if not is_measurement(obj)]
    unique=[]
    for obj in candidates:
        # Native word/span representations and duplicate paint passes may agree
        # exactly. Separate printed occurrences, even equal numbers, are ambiguous.
        if any(normalize(obj.label)==normalize(other.label)
               and max(abs(a-b)*1000/(scene.width if i%2==0 else scene.height)
                       for i,(a,b) in enumerate(zip(obj.bbox,other.bbox)))<=0.01
               for other in unique):
            continue
        unique.append(obj)
    if len(unique)!=1:
        return None
    chosen=unique[0]
    return QueryPlan.model_validate({'queries':{'q':{'operation':'select','selection':{
        'category':chosen.category,'ids':[chosen.id],'normalized_bbox':bounds}}},'unit':'text',
        'interpretation':'rule:source-region-text; selected-page bounds padded by at most 0.005/1000 for authored rounding'})


def area_plan(question,scene,unit=None):
    """Compile source quantities, retaining measurement basis and aggregation."""
    text=str(question).strip().rstrip(' ?!.')
    square=r'm[2²]|ft[2²]'
    english=re.fullmatch(r'(?:(?:what is|give)(?: the)? )?(?P<total>total |sum of (?:the )?)?'
        r'(?P<modifiers>(?:(?:printed|derived|net|gross|floor) ){0,3})area'
        r'(?: in (?P<unit>'+square+r'))? of (?P<target>.+)',text,re.I)
    german=re.fullmatch(r'wie (?:gross|groß) ist die (?P<basis>nettofläche|nettoflaeche|bruttofläche|bruttoflaeche|fläche|flaeche) '
        r'(?:von|des) (?P<target>.+)',text,re.I)
    french=re.fullmatch(r'quelle est la (?:surface|superficie)(?: (?P<basis>nette|brute|imprimée|calculée))? de la (?P<target>.+)',text,re.I)
    finnish=re.fullmatch(r'mikä on huoneen (?P<target>.+) (?:pinta-ala|ala)(?: (?P<unit>'+square+r'))?',text,re.I)
    rectangular=re.fullmatch(r'calculate the rectangular (?P<target>[a-zÀ-ž][a-zÀ-ž ]{0,50}?) floor area in (?P<unit>'+square+r') from its dimensions',text,re.I)
    converted=re.fullmatch(r'convert the printed (?P<target>[a-zÀ-ž][a-zÀ-ž ]{0,50}?)(?: area)? (?:in|into) (?P<unit>'+square+r')',text,re.I)
    total=False
    output=None
    if english:
        words=english['modifiers'].casefold().split()
        if len(set(words))!=len(words) or {'net','gross'}<=set(words) or {'printed','derived'}<=set(words):
            return None
        basis='_'.join(word for word in ('printed','derived','net','gross') if word in words) or 'generic'
        target=english['target']
        output=english['unit']
        total=bool(english['total'])
    elif german:
        source=german['basis'].casefold()
        basis='net' if source.startswith('netto') else 'gross' if source.startswith('brutto') else 'generic'
        target=german['target']
    elif french:
        basis={'nette':'net','brute':'gross','imprimée':'printed','calculée':'derived'}.get((french['basis'] or '').casefold(),'generic')
        target=french['target']
    elif finnish:
        basis='generic'
        target='room '+finnish['target']
        output=finnish['unit']
    elif rectangular or converted:
        found=rectangular or converted
        basis='derived' if rectangular else 'printed'
        target=found['target']
        output=found['unit']
    else:
        return None
    trailing=re.search(r' (?:in|into|en) ('+square+r')$',target,re.I)
    if trailing:
        if output and normalize(output)!=normalize(trailing[1]):
            return None
        output=trailing[1]
        target=target[:trailing.start()]
    output=normalize(output or unit or 'm2')
    if output not in ('m2','ft2'):
        return None
    aggregate=False
    if re.match(r'all rooms\b',target,re.I):
        counted=count_plan('Count '+target,scene,'count')
        if counted is None or len(counted.queries)!=1 or counted.formula:
            return None
        counted_query=next(iter(counted.queries.values()))
        if counted_query.operation!='count' or counted_query.selection.category!='room':
            return None
        selection=counted_query.selection.model_dump()
        aggregate=True
    else:
        number=r'([a-z]?\d+(?:\.\d+)?[a-z]?)'
        numbered=re.fullmatch(r'(?:room|raum|raums|zimmer|zimmers|pièce|piece) '+number+r'(?:\s*\(([^()]*)\))?',target,re.I)
        apartment=re.fullmatch(r'apartment (.+)',target,re.I)
        labelled=literal_room_count('Count '+target)
        if numbered:
            selection={'category':'room','number':numbered[1]}
            if numbered[2] is not None:
                literal=parenthetical_label(numbered[2])
                if literal is None:
                    return None
                selection['label']=literal
        elif apartment:
            raw=apartment[1]
            quoted=quoted_label(raw)
            identifier=quoted[0] if quoted and not quoted[1] else raw if re.fullmatch(r'[a-z0-9][a-z0-9.-]{0,63}',raw,re.I) else None
            if identifier is None:
                return None
            resolved=scope_id(scene,'apartment',identifier)
            if resolved is None:
                return None
            selection={'category':'apartment','ids':[resolved]}
        elif labelled:
            selection=next(iter(labelled.queries.values())).selection.model_dump()
        elif re.fullmatch(r'[a-zÀ-ž][a-zÀ-ž ]{0,50}',target,re.I) and any(
                obj.category=='room' and obj.label.casefold()==target.casefold() for obj in scene.objects):
            selection={'category':'room','label':target}
        else:
            return None
    # A single apartment total is its own explicit source quantity. It is never
    # replaced by the sum of whichever constituent rooms happen to be recorded.
    if total and selection['category']=='room' and not aggregate and 'number' not in selection:
        return None
    return QueryPlan.model_validate({'queries':{'q':{'operation':'sum','selection':selection,'quantity':'m2',
        'area_basis':basis,'sum_mode':'aggregate' if aggregate else 'single_source'}},'unit':output,
        'interpretation':'rule:source-area; explicit basis and aggregation'})


def source_value_plan(question,scene,unit=None):
    if 'page region' in normalize(question):
        return region_text_plan(question,scene,unit)
    area=area_plan(question,scene,unit)
    if area is not None:
        return area
    text=str(question).strip().rstrip(' ?!.')
    number=r'([a-z]?\d+(?:\.\d+)?[a-z]?)'
    label=r'(?:\s*\(([^()]*)\))?'
    patterns=[
        (r'(?:what is the |give the )?(?:printed )?length of (?:room|raum) '+number+label+r'(?: (?:in|into) (m|ft))?','m'),
    ]
    for pattern,quantity in patterns:
        match=re.fullmatch(pattern,text,re.I)
        if not match:
            continue
        output=normalize(match[3] or unit or quantity)
        if output not in ({'m2','ft2'} if quantity=='m2' else {'m','ft'}):
            return None
        selection={'category':'room','number':match[1]}
        if match[2] is not None:
            literal=parenthetical_label(match[2])
            if literal is None:
                return None
            selection['label']=literal
        return QueryPlan.model_validate({'queries':{'q':{'operation':'sum','selection':selection,'quantity':quantity}},
                                         'unit':output,'interpretation':'rule:source-quantity'})
    printed=re.fullmatch(r'(?:what is the (?:printed )?|give the )(name|label|number) of room '+number,text,re.I)
    if printed and unit in (None,'text'):
        return QueryPlan.model_validate({'queries':{'q':{'operation':'select','selection':{'category':'room','number':printed[2]},
                                                        'text_field':'number' if printed[1].casefold()=='number' else 'label'}},
                                         'unit':'text','interpretation':'rule:printed-room-field'})
    return None


def guard_area_plan(question,scene,plan,unit=None):
    """Enforce source-area requirements for rule, local and hosted plans alike."""
    plan=QueryPlan.model_validate(plan.model_dump() if isinstance(plan,QueryPlan) else plan)
    normalized=normalize(question)
    if plan.unit in ('m2','ft2') and any(q.operation=='sum' and q.quantity=='m2' for q in plan.queries.values()):
        independent=area_plan(question,scene,unit)
        if independent is not None:
            def area_meaning(query):
                meaning=query.model_dump(exclude={'area_basis'})
                for field in ('label','number'):
                    if meaning['selection'][field] is not None:
                        meaning['selection'][field]=meaning['selection'][field].casefold()
                return meaning
            if len(plan.queries)!=1 or plan.formula or plan.assumptions:
                raise ValueError('Compiler changed recognized area meaning')
            candidate=next(iter(plan.queries.values()))
            expected=next(iter(independent.queries.values()))
            if area_meaning(candidate)!=area_meaning(expected) or candidate.area_basis not in ('generic',expected.area_basis):
                raise ValueError('Compiler changed recognized area meaning')
            # Legacy known_form runs first and lacks these fields. Restore the
            # independently parsed requirement instead of dropping its basis.
            plan=independent
        elif re.search(r'\b(?:net|gross|printed|derived|nettofläche|nettoflaeche|bruttofläche|bruttoflaeche)\b|'
                       r'(?:surface|superficie) (?:nette|brute|imprimée|calculée)',normalized):
            raise ValueError('The requested area semantics cannot be completely resolved')
    if unit in ('m2','m²','ft2','ft²','m','ft','text','count') and plan.unit!=normalize(unit):
        raise ValueError('Compiler changed requested unit')
    return plan


def guard_plan(question,scene,plan,unit=None):
    """Reject known semantic mismatches; schema validity alone is insufficient."""
    plan=QueryPlan.model_validate(plan.model_dump() if isinstance(plan,QueryPlan) else plan)
    normalized=normalize(question)
    if 'page region' in normalized:
        # Legacy known_form recognized the exact authored question before this
        # scene-aware parser existed. Replace that broad bbox plan with the same
        # independently resolved single source fact; never concatenate ambiguity.
        resolved=region_text_plan(question,scene,unit)
        if resolved is None:
            raise MissingEvidence('The selected page region has no unique visible printed text/number matching the complete request')
        return resolved
    plan=guard_area_plan(question,scene,plan,unit)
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
