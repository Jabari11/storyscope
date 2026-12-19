"""Local Anagram inference with DOCX extraction and a self-contained highlighted HTML report.

Run with the isolated Anagram Python environment. No manuscript uploads or model
downloads occur here: provide an already downloaded local checkpoint directory.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
LABELS = {'H':'Human label', 'AA':'AI-assisted label', 'AG':'AI-generated label',
          'NA':'Not mapped to assessed text', 'CONFLICT':'Conflicting source mappings'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract_text(path):
    path = Path(path)
    raw = path.read_bytes()
    metadata = dict(input_filename=path.name, input_sha256=digest(raw), input_size_bytes=len(raw))
    if path.suffix.lower() in {'.txt','.md'}:
        text = raw.decode('utf-8')
        return text, {**metadata,'conversion':'UTF-8 bytes decoded without newline conversion'}
    if path.suffix.lower() != '.docx':
        raise ValueError('Use .docx, .txt or .md; text files must be UTF-8')
    with ZipFile(path) as archive:
        info = archive.getinfo('word/document.xml')
        if info.file_size > 64*1024*1024:
            raise ValueError('DOCX document XML exceeds the 64 MiB extraction limit')
        document = ET.fromstring(archive.read(info))
        if any(document.find('.//'+W+name) is not None for name in ('ins','del','moveFrom','moveTo','txbxContent','altChunk')):
            raise ValueError('DOCX contains tracked insertions/deletions, moved text, text boxes or embedded text. '
                             'Export the intended reading view to UTF-8 text first; no text was silently removed.')
        for name in ('footnotes','endnotes'):
            member = f'word/{name}.xml'
            if member in archive.namelist():
                notes = ET.fromstring(archive.read(member))
                if any(int(item.get(W+'id','-1')) > 0 for item in notes):
                    raise ValueError('DOCX has footnotes/endnotes. Export the intended reading view to UTF-8 text first.')
        body = document.find(W+'body')
        if body is None:
            raise ValueError('No DOCX document body')
        paragraphs = []
        mapping = []
        cursor = 0
        for index,p in enumerate(body.iter(W+'p')):
            pieces=[]
            for node in p.iter():
                if node.tag == W+'t': pieces.append(node.text or '')
                elif node.tag == W+'tab': pieces.append('\t')
                elif node.tag in {W+'br',W+'cr'}: pieces.append('\n')
            value=''.join(pieces)
            if not value:
                continue
            if paragraphs: cursor+=2
            mapping.append(dict(body_paragraph_index=index,start=cursor,end=cursor+len(value)))
            paragraphs.append(value);cursor+=len(value)
        text='\n\n'.join(paragraphs)
        metadata.update(conversion='DOCX body XML reading order; paragraphs separated by two linefeeds',
                        paragraph_mapping=mapping, tables=len(list(body.iter(W+'tbl'))),
                        omitted_parts='Page headers/footers, comments and image content are outside this prose extraction.',
                        source_offset_basis='Offsets refer to saved input.txt, not DOCX ZIP bytes or Word page positions')
    return text,metadata


def mapped_runs(text,result):
    """Preserve every source character and mark unassessed gaps explicitly.

    Normalization can create repeated or overlapping source ranges. Different
    overlapping labels remain conflicts rather than last-write-wins decisions.
    """
    events=defaultdict(Counter)
    events[0];events[len(text)]
    for passage in result['passages']:
        for segment in passage['segments']:
            label=segment['label']
            if label not in {'H','AA','AG'}:
                raise ValueError('Unknown Anagram segment label')
            for start,end in segment['source_ranges']:
                if type(start) is not int or type(end) is not int or not 0<=start<=end<=len(text):
                    raise ValueError('Anagram source range falls outside the saved input text')
                if start==end:continue
                events[start][label]+=1;events[end][label]-=1
    active=Counter();runs=[]
    boundaries=sorted(events)
    for start,end in zip(boundaries,boundaries[1:]):
        active.update(events[start])
        labels={label for label,n in active.items() if n>0}
        label=next(iter(labels)) if len(labels)==1 else ('CONFLICT' if labels else 'NA')
        if runs and runs[-1]['label']==label:
            runs[-1]['end']=end
        else:runs.append(dict(start=start,end=end,label=label))
    return runs


def render_report(text,result,provenance):
    e=html.escape
    share=result['ai_share']
    score='Not assessed' if share is None else f'{100*share:.2f}%'
    counts=result['character_counts']
    coverage=result['coverage'].get('retained_fraction')
    retained='Unavailable' if coverage is None else f'{100*coverage:.2f}%'
    runs=mapped_runs(text,result)
    marked=''.join(f'<span class="{run["label"]}" title="{e(LABELS[run["label"]])}; '
                   f'characters {run["start"]}–{run["end"]}">{e(text[run["start"]:run["end"]])}</span>' for run in runs)
    legend=' '.join(f'<span class="key {label}">{e(title)}</span>' for label,title in LABELS.items())
    findings=''.join('<li>'+e(f"{f.get('action','')}: {f.get('reason','')}")+'</li>' for f in result['findings']) or '<li>None</li>'
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'none'">
<title>Anagram local report — {e(provenance['input_filename'])}</title>
<style>body{{font:17px/1.6 system-ui,sans-serif;max-width:1000px;margin:32px auto;padding:0 24px;color:#17212b;background:#fff}}
h1{{line-height:1.2}} .key{{display:inline-block;padding:3px 7px;margin:3px;border-radius:4px;font-size:14px}}
.H{{background:#d5f1e0}}.AA{{background:#fff0b8}}.AG{{background:#ffd3d1}}.NA{{color:#747b84;background:#f0f1f3}}
.CONFLICT{{background:#e3d8fa;border-bottom:2px dotted #65458d}}.prose{{white-space:pre-wrap;font:18px/1.85 Georgia,serif;padding:20px;border:1px solid #ccd3db}}
code{{overflow-wrap:anywhere}}details{{margin:16px 0}}.summary{{padding:16px;background:#f5f7fa;border-radius:8px}}
@media print{{body{{max-width:none;margin:0}}details{{display:block}}.H,.AA,.AG{{print-color-adjust:exact}}}}</style>
<h1>Anagram local document report</h1>
<p>{e(provenance['input_filename'])}</p>
<div class="summary"><strong>Verdict: {e(result['verdict'] or 'Not assessed')}</strong><br>
Status: {e(result['status'])} · Weighted AI share: {score}<br>
Assessed source coverage (non-whitespace): {retained}<br>
Model-labeled characters, including spaces: H {counts['H']:,} · AA {counts['AA']:,} · AG {counts['AG']:,}</div>
<p>The weighted share is (AG + 0.5 × AA) ÷ (H + AA + AG) over the normalized assessed text.
These are detector labels and do not establish authorship. The assisted label does not reconstruct your editing history.</p>
<p>{legend}</p>
<details><summary>Interpretation and preprocessing</summary>
<p>Anagram supplies neural passage labels, not StoryScope narrative feature explanations. Its preprocessing
findings below describe text normalization or exclusions; they are not reasons for the authorship labels.
Scores for a complete manuscript can differ from scores for individual chapters or excerpts.</p>
<ul>{findings}</ul><p>{e(provenance.get('omitted_parts','Original UTF-8 text preserved.'))}</p></details>
<div class="prose">{marked}</div>
<details><summary>Reproduction details</summary><pre>{e(json.dumps(provenance,ensure_ascii=False,indent=2))}</pre></details>
<p>Raw detector output: <code>anagram.raw.json</code>. Exact assessed input: <code>input.txt</code>.
For DOCX, highlights refer to the saved text conversion, not Word page layout.</p></html>'''


def run(input_path,output_dir,checkpoint,*,assume_english=False,threads=4,batch_size=1):
    if threads<1 or batch_size<1:raise ValueError('Threads and batch size must be positive')
    text,provenance=extract_text(input_path)
    checkpoint=Path(checkpoint).resolve()
    if not (checkpoint/'config.json').is_file():
        raise ValueError('Provide an already downloaded local Anagram checkpoint directory')
    folder=Path(output_dir).resolve()
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'input.txt').write_bytes(text.encode('utf-8'))
    shutil.copyfile(input_path,folder/('original'+Path(input_path).suffix.lower()))
    # Model loading and inference are deliberately offline, including hub telemetry.
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    os.environ.setdefault('NUMBA_CACHE_DIR',str(folder.parent/'numba-cache'))
    import torch
    from anagram.detector.checkpoints import load_model
    from anagram.detector.inference import detect
    torch.set_num_threads(threads)
    started=time.perf_counter()
    model=load_model(checkpoint,device='cpu')
    model.batch_size=batch_size
    result=detect(model,text,assume_english=assume_english)
    elapsed=time.perf_counter()-started
    from anagram import __file__ as package_file
    package=Path(package_file).parent
    source_hashes={p.relative_to(package).as_posix():digest(p.read_bytes()) for p in package.rglob('*.py')}
    checkpoint_files={}
    for p in sorted(checkpoint.rglob('*')):
        if p.is_file() and '.cache' not in p.parts:
            with p.open('rb') as stream:
                checkpoint_files[p.relative_to(checkpoint).as_posix()]=hashlib.file_digest(stream,'sha256').hexdigest()
    provenance.update(text_sha256=digest(text.encode('utf-8')),characters=len(text),words_whitespace=len(text.split()),
                      created_at_utc=datetime.now(timezone.utc).isoformat(),checkpoint=str(checkpoint),
                      checkpoint_sha256=checkpoint_files,checkpoint_config=model.meta,installed_source_sha256=source_hashes,
                      anagram_version=importlib.metadata.version('anagram-detector'),torch_version=torch.__version__,
                      python_version=os.sys.version,device='cpu',threads=threads,batch_size=batch_size,
                      assume_english=assume_english,offline=True,elapsed_seconds=elapsed,
                      explanation_type='Neural label localization; no narrative feature explanations')
    for name,value in [('anagram.raw.json',result),('provenance.json',provenance)]:
        (folder/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (folder/'report.html').write_text(render_report(text,result,provenance),encoding='utf-8')
    print(f"{result['status']} / {result['verdict']}; elapsed {elapsed:.1f}s; report: {folder/'report.html'}")
    return folder


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'outputs/research/anagram-cache/ettin-400m')
    p.add_argument('--assume-english',action='store_true');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=1)
    args=p.parse_args(argv)
    try:run(args.input,args.output_dir,args.checkpoint,assume_english=args.assume_english,threads=args.threads,batch_size=args.batch_size)
    except (OSError,ValueError,KeyError,ImportError,ET.ParseError) as error:p.error(str(error))
    return 0


if __name__=='__main__':raise SystemExit(main())
