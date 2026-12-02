"""PDF text ingestion with stable provenance; no OCR or inference."""
import collections,hashlib,json,re
from pathlib import Path
import pymupdf as fitz
from environment import ROOT, SOURCE_PDF_ROOT
from legacy_rules import extract_page_blocks
VERSION='five-manual-ingestion-6'
def clean(text):
    text=re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]',' ',text)
    text=re.sub(r'(?<=[A-Za-z])-\s*\n\s*(?=[a-z])','',text)
    return ' '.join(text.split())
def title_clean(text):
    text=clean(text)
    words=text.split()
    if len(words)>4 and sum(len(w)==1 for w in words)/len(words)>.65:
        text=''.join(words)
    return text
def registry():
    rows=json.loads((ROOT/'manuals.json').read_text(encoding='utf-8'))
    for row in rows:
        row['path']=str(SOURCE_PDF_ROOT/row['file'])
        p=Path(row['path'])
        if not p.is_file():raise FileNotFoundError(p)
        row['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
    return rows
def page_lines(page):
    result=[]
    for b in page.get_text('dict',flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']:
        for line in b.get('lines',[]):
            if abs(line.get('dir',(1,0))[1])>.2:continue
            spans=[s for s in line['spans'] if s['text'].strip()]
            if not spans:continue
            result.append(dict(text=clean(''.join(s['text'] for s in spans)),bbox=list(line['bbox']),
                size=max(s['size'] for s in spans),bold=any(re.search('Bold|Medium|Semibold',s['font'],re.I) for s in spans)))
    return result
def is_heading(line,profile):
    t=line['text']
    if not t or len(t)>160:return False
    if profile=='bmw':return line['bold'] and (line['size']>=12 or (len(t)<85 and t.endswith(':')))
    if profile=='porsche':return line['bold'] and line['size']>=9
    return (line['bold'] and line['size']>=8.5) or (len(t)<100 and sum(c.isalpha() for c in t)>5 and t.upper()==t)
def table_units(page,lines):
    """Use detected cell geometry, not find_tables.extract's damaged word spacing."""
    output=[];boxes=[];issues=[]
    try:tables=page.find_tables().tables
    except Exception as exc:return [],[],['table_detection_failed: '+str(exc)]
    for table in tables:
        if table.row_count<2 or table.col_count<2:continue
        cells=table.rows[0].cells
        headers=[(k,c,clean(page.get_text('text',clip=fitz.Rect(c)))) for k,c in enumerate(cells) if c]
        nonempty=[h for h in headers if h[2]]
        if len(nonempty)<2 or not all(re.search('[A-Za-z]',h[2]) for h in nonempty):continue
        nearby=sorted([l for l in lines if l['bbox'][3]<=table.bbox[1]+1 and l['bold'] and len(l['text'])<150],key=lambda l:l['bbox'][3])
        drive_titles=[l for l in nearby if '4X4' in l['text'].upper()]
        title=title_clean((drive_titles or nearby)[-1]['text']) if (drive_titles or nearby) else ''

        notes=' '.join(l['text'] for l in lines if l['text'].startswith('*') and l['bbox'][1]>table.bbox[3]-2 and l['bbox'][1]<table.bbox[3]+24)
        made=[]
        if re.sub(r'\W','',nonempty[0][2]).upper()=='DRIVEMODES':
            # Headers can span several narrow gear-selection subcolumns.
            modes=nonempty[1:]
            for row in table.rows[1:]:
                labelcell=row.cells[0]
                if not labelcell:continue
                label=clean(page.get_text('text',clip=fitz.Rect(labelcell)))
                if not label:continue
                for j,(_,cell,mode) in enumerate(modes):
                    right=modes[j+1][1][0] if j+1<len(modes) else table.bbox[2]
                    region=fitz.Rect(cell[0],labelcell[1],right,labelcell[3])
                    value=clean(page.get_text('text',clip=region))
                    if not value:continue # Blank cells never mean unavailable.
                    markers=set(re.findall(r'\*+',value))
                    applicable=' '.join(note.strip() for note in notes.split('|')
                                        if re.match(r'\*+',note.strip()) and re.match(r'\*+',note.strip())[0] in markers)
                    made.append(dict(text=title+'. Drive mode: '+mode+'. '+label+': '+value+(' Applicable marked footnotes: '+applicable if applicable else ''),
                                     section='Electronic locking differential',kind='table',bbox=list(region),headers=[title,mode,label]))
        else:
            # Ordinary row records retain each column name and cell association.
            for row in table.rows[1:]:
                values=[]
                for k,c,h in headers:
                    cell=row.cells[k] if k<len(row.cells) else None
                    if cell:
                        value=clean(page.get_text('text',clip=fitz.Rect(cell)))
                        if value:values.append(h+': '+value)
                if len(values)>=2:
                    made.append(dict(text=(title+'. ' if title else '')+'; '.join(values)+(' Footnotes: '+notes if notes else ''),
                                     section=title or 'Table',kind='table',bbox=list(row.bbox),headers=[h for _,_,h in headers]))
        if made:output.extend(made);boxes.append(list(table.bbox))
    return output,boxes,issues
def toyota_units(page,section):
    text=extract_page_blocks(page)['text'];paragraphs=[]
    for raw in re.split(r'\n\s*\n',text):
        t=' '.join(raw.split())
        if paragraphs and t and t[0].islower() and not re.search(r'[.!?:]$',paragraphs[-1]):paragraphs[-1]+=' '+t
        else:paragraphs.append(t)
    units=[]
    for t in paragraphs:
        restriction=re.search(r'\b(?:use|operat\w*)\b.*\bonly\b|\bonly\b.*\b(?:use|operat\w*)\b',t,re.I)
        condition=re.match(r'^if\b',t,re.I) and re.search(r'\b(?:function|system|feature)\b',t,re.I) and re.search(r'\b(?:not|cannot|never)\b',t,re.I)
        if units and len(t)<220 and (restriction or condition) and re.search(r'\b(?:function|system|feature)\b',t,re.I):units[-1]['text']+=' '+t
        elif len(t)>=70:units.append(dict(text=t,section=section,kind='toyota_original'))
    return units
def locate_toyota_regions(page, units):
    """Locate retained text in the original column order, including short notes."""
    blocks = sorted(page.get_text("blocks"), key=lambda b: (
        (b[0]+b[2])/2 >= page.rect.width/2, b[1]))
    compact = lambda t: re.sub(r"[^a-z0-9]", "", t.casefold())
    stream = ""
    offsets = []
    for b in blocks:
        start = len(stream)
        stream += compact(b[4])
        offsets.append((start, len(stream), b))
    for unit in units:
        text = unit["text"]
        key = compact(text)
        start = stream.find(key)
        if start < 0:
            unit["issues"] = ["unresolved_source_region"]
            continue
        end = start + len(key)
        hits = [b for a,z,b in offsets if a < end and z > start]
        unit["source_regions"] = [list(b[:4]) for b in hits]
        # A column can end after the first word of the next sentence.
        # Join only when its continuation is an adjacent, lowercase PDF block.
        tail = re.search(r"[.!?] +([A-Z][a-z]+)$", text)
        if tail:
            following = next((b for a,z,b in offsets if a == end and z>a), None)
            if following and following[4].lstrip()[:1].islower():
                continuation = clean(following[4])
                if re.fullmatch(r"[^.!?]+[.!?]", continuation):
                    unit["text"] += " " + continuation
                    unit["source_regions"].append(list(following[:4]))
                    continue
            unit["issues"] = ["unfinished_column_tail"]
            unit["usable_end"] = tail.start(1)
    # Match a starred feature heading to its own immediately following note.
    for h,n in zip(blocks, blocks[1:]):
        if not clean(h[4]).endswith("*") or not re.fullmatch(
                r"\*\s*:\s*if equipped",clean(n[4]),re.I):
            continue
        for u in units:
            if compact(u["section"]) == compact(h[4]):
                u["qualifier"] = clean(n[4]).split(":")[-1].strip()
                u["qualifier_region"] = list(n[:4])
                if u["qualifier"].lower() not in u["text"].lower():
                    u["text"] += " " + u["qualifier"] + "."

def layout_units(page,profile,lines,table_boxes,previous_section):
    usable=[]
    for l in lines:
        x0,y0,x1,y1=l['bbox'];t=l['text']
        if not t or re.fullmatch(r'[\W\d_]+',t) or y0>page.rect.height*.95:continue
        if any(fitz.Rect(b).contains(fitz.Point((x0+x1)/2,(y0+y1)/2)) for b in table_boxes):continue
        if re.search(r'^(?:20\d\d BRONCO|PAGES|/ )',t):continue
        usable.append(l)
    # Body-line starts identify actual columns; full-width headings are separate.
    anchors=[]
    if profile=='ford':
        counts=collections.Counter(round(l['bbox'][0]/12)*12 for l in usable if len(l['text'])>15 and l['bbox'][2]-l['bbox'][0]<page.rect.width*.47 and not is_heading(l,profile))
        for x,count in counts.most_common():
            if count>=4 and all(abs(x-a)>70 for a in anchors):anchors.append(x)
            if len(anchors)==3:break
    anchors=sorted(anchors) or [0]
    wide=[l for l in usable if len(anchors)>1 and l['bbox'][2]-l['bbox'][0]>page.rect.width*.6 and is_heading(l,profile)]
    page_titles=sorted([l for l in usable if is_heading(l,profile)],key=lambda l:(l['bbox'][1],l['bbox'][0]))
    global_title=title_clean(wide[0]['text']) if wide else (title_clean(page_titles[0]['text']) if page_titles else previous_section)
    columns=[[] for _ in anchors]
    for l in usable:
        if l in wide:continue
        # Indented command text and flush-left notes belong to the same
        # column. Pick the nearest observed margin, not the previous margin.
        idx=min(range(len(anchors)), key=lambda k:abs(l['bbox'][0]-anchors[k]))
        columns[idx].append(l)
    out=[];last_section=global_title
    qualifier='If equipped.' if any(re.search(r'\*\s*if equipped',l['text'],re.I) for l in lines) else ''
    for column_index,col in enumerate(columns):
        merged=[]
        for line in sorted(col,key=lambda l:(round(l['bbox'][1]/2),l['bbox'][0])):
            prior=next((v for v in reversed(merged) if abs(v['bbox'][1]-line['bbox'][1])<2 and -1<=line['bbox'][0]-v['bbox'][2]<=40 and abs(v['size']-line['size'])<1),None)
            if prior:
                prior['text']=clean(prior['text']+' '+line['text'])
                prior['bbox']=list(fitz.Rect(prior['bbox'])|fitz.Rect(line['bbox']))
            else:merged.append(dict(line))
        col=sorted(merged,key=lambda l:(l['bbox'][1],l['bbox'][0]))
        section=global_title;parent=global_title;parts=[];bbox=None;heading_star=False
        def flush():
            nonlocal parts,bbox
            text=clean(' '.join(parts))
            if text and re.search('[A-Za-z]',text):
                # Preserve short steps; only discard isolated decorative fragments.
                if len(text)>=12:
                    if heading_star and qualifier and 'if equipped' not in text.lower():text+=' '+qualifier
                    out.append(dict(text=text,section=section or 'Unclassified',kind='paragraph',bbox=bbox,column=column_index))
            parts=[];bbox=None
        for l in col:
            t=l['text']
            if is_heading(l,profile):
                # Consecutive heading lines belong together when vertically adjacent.
                if not parts and section and bbox and l['bbox'][1]-bbox[3]<8 and not re.match(r'^\d+\s',t):
                    section=title_clean(section+' '+t)
                else:flush();section=title_clean(t)
                if profile in ('bmw','porsche'):
                    if l['size']>=10.5:parent=section
                    elif parent and section!=parent:section=parent+' / '+section
                heading_star='*' in section;bbox=l['bbox'];last_section=section
                continue
            if t.lower() in ('needs update','*if equipped'):continue
            if len(' '.join(parts))>900 and parts[-1].endswith(('.','!','?')) and not re.match(r'^(?:if|when|unless|only|however|note|warning|\*|\d+[.)])\b',t,re.I):flush()
            parts.append(t)
            bbox=list(fitz.Rect(bbox)|fitz.Rect(l['bbox'])) if bbox else l['bbox']
        flush()
    return out,last_section
def repair_page_units(page, manual, number, base, tables, section):
    if (manual, number) == ('toyota', 29):
        blocks = page.get_text('blocks')
        orange = next(b for b in blocks if clean(b[4]) == 'Orange')
        # Align the three cells by their common bottom edge.
        cells = sorted((b for b in blocks if b[0] >= orange[0] and
                        abs(b[3]-orange[3]) < 13), key=lambda b:b[0])
        headers = ['Display', 'Status', 'Action to be taken']
        if len(cells) != len(headers):
            raise ValueError('Unexpected Toyota display table layout')
        tables.append(dict(kind='table', section=section, headers=headers,
                           text='; '.join(h+': '+clean(b[4]) for h,b in zip(headers,cells)),
                           bbox=list(fitz.Rect(cells[0][:4]) | fitz.Rect(cells[-1][:4]) | fitz.Rect(cells[1][:4]))))
    if manual != 'porsche' or number not in (8, 13):
        return
    blocks = page.get_text('blocks')
    if number == 8:
        heading = 'How do I adjust the steering wheel?'
        start = next(i for i, block in enumerate(blocks) if clean(block[4]) == heading)
        instruction = blocks[start + 1]
        if not clean(instruction[4]).startswith('Move the switch '):
            raise ValueError('Unexpected steering-column instruction block')
        base[:] = [unit for unit in base if not unit['section'].startswith(heading)]
        base.append(dict(kind='paragraph', column=0, section=heading,
                         bbox=list(fitz.Rect(instruction[:4])), text=clean(instruction[4])))
    headings = (['How do I turn on the heated steering wheel?'] if number == 8 else
                ['Applying the parking brake', 'Manually releasing the parking brake'])
    topic = headings[0] if number == 8 else 'How do I activate the electric parking brake?'
    base[:] = [u for u in base if not u['section'].startswith(topic)]
    for heading in headings:
        start = next(i for i,b in enumerate(blocks) if clean(b[4]) == heading)
        body = []
        for b in blocks[start+1:]:
            t = clean(b[4])
            if t.endswith('?') or t in headings:
                break
            body.append(b)
        rect = fitz.Rect(blocks[start][:4])
        for b in body:
            rect |= fitz.Rect(b[:4])
        base.append(dict(kind='paragraph', column=0, section=heading, bbox=list(rect),
                         text=heading+' '+clean(' '.join(b[4] for b in body))))

def ingest():
    manuals=registry();units=[];summary=[]
    for m in manuals:
        doc=fitz.open(m['path']);section='';start=len(units);page_notes=[];original_count=0
        for n,page in enumerate(doc,1):
            lines=page_lines(page)
            tables,boxes,issues=table_units(page,lines)
            if m['profile']=='toyota':
                spans=[s for b in page.get_text('dict',flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
                title=' '.join(s['text'].strip() for s in spans if 40<=s['bbox'][1]<75 and s['bbox'][0]<page.rect.width/2-10 and 10.4<=s['size']<=11.0).strip()
                if len(title)>5:section=title
                base=toyota_units(page,section);original_count+=len(base);locate_toyota_regions(page,base)
                # Keep the original Toyota units intact; tables are supplementary.
            else:base,section=layout_units(page,m['profile'],lines,boxes,section)
            repair_page_units(page,m['profile'],n,base,tables,section)
            for item in base+tables:
                item['section']=item.get('section') or 'Unclassified'
                t=item['text'];uid=m['manual_id']+':'+str(n)+':'+hashlib.sha256((item['section']+'|'+t).encode()).hexdigest()[:12]
                if any(u['unit_id']==uid for u in units[start:]):continue
                raw_page=page.get_text('text')
                missing_icon=bool(re.search(r'the\s*/\s*button',clean(raw_page)))
                image_dependent=bool(re.search(r'(?:the\s+)?/\s*button|[\ufffd]',t)) or (missing_icon and 'button' in t.lower())
                if image_dependent and missing_icon:t=re.sub(r'the\s*(?:/\s*)?button','the [unreadable button symbol] button',t)
                if item.get('bbox') and 'source_regions' not in item:
                    item['source_regions']=[item['bbox']]
                if image_dependent:item.setdefault('issues',[]).append('image_dependent')
                units.append(dict(item,text=t,unit_id=uid,manual_id=m['manual_id'],manual_name=m['name'],vehicle=m['vehicle'],model=m['model'],pdf_page=n,pdf_pages=[n],page=n,image_dependent=image_dependent,source_sha256=m['sha256']))
            page_notes.append(dict(page=n,table_records=len(tables),issues=issues,image_count=len(page.get_image_info()),text_characters=len(clean(page.get_text()))))
        summary.append(dict(manual_id=m['manual_id'],pages=len(doc),units=len(units)-start,toyota_original_units=original_count,page_notes=page_notes))
    fingerprint=hashlib.sha256(json.dumps({'version':VERSION,'manuals':manuals,'units':units},sort_keys=True).encode()).hexdigest()
    return {'version':VERSION,'corpus_sha256':fingerprint,'manuals':manuals,'units':units,'summary':summary}
if __name__=='__main__':
    import datetime
    data=ingest();path=ROOT/'results'/('ingestion-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json')
    path.parent.mkdir(parents=True,exist_ok=True)   # portable copy: results/ is not committed
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
    print(json.dumps({'record':str(path),'summary':[{k:v for k,v in s.items() if k!='page_notes'} for s in data['summary']]}))
