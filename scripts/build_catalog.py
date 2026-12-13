"""Build both static catalog formats from reviewed project profiles."""
from pathlib import Path
from html import escape as esc
import json
import re

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://sandeshbagmare.github.io/low-memory-llm-guide/'
GROUPS = {'inference': 'Local inference', 'edge': 'Edge and desktop', 'serving': 'Serving and runtimes', 'training': 'Training and tuning', 'offload': 'Offloading'}
FIELDS = [('memory', 'Hardware and memory'), ('speed', 'Speed evidence'), ('how', 'How it works'), ('trace', 'Inside the implementation'), ('caveat', 'Limitations')]
profiles, entries = [], []
for category, label in GROUPS.items():
    for item in json.loads((ROOT / 'content' / (category + '.json')).read_text()):
        slug = re.sub('[^a-z0-9]+', '-', item['repo'].split('/')[-1].lower()).strip('-')
        assert slug and not any(p['id'] == slug for p in profiles)
        profiles.append(dict(item, category=category, id=slug, url=BASE+'catalog.html#'+slug))
        body = ''
        for field, title in FIELDS:
            if field == 'trace' and not item.get(field):
                continue
            body += f'<h3>{title}</h3><p>{esc(item[field])}</p>\n'
            if field == 'trace':
                body += '<a href="'+esc(item['code'])+'">Inspect the source code on GitHub</a>\n'
        sources = ''.join(f'<li><a href="{esc(u)}">{esc(u)}</a></li>' for u in item['sources'])
        entries.append(f'''<details class="entry" id="{slug}" data-category="{category}">
<summary><h2>{esc(item['name'])}</h2><span class="meta">{esc(item['platform'])} · {esc(item['use'])}</span></summary>
<nav class="toc" aria-label="{esc(item['name'])} links"><a href="{esc(item['repo'])}">GitHub repository</a><a href="catalog.html#{slug}">Direct link</a></nav>
{body}<h3>Setup steps</h3><pre><code>{esc(item['setup'])}</code></pre>
<h3>Primary sources</h3><ul>{sources}</ul></details>''')

opts = ''.join(f'<option value="{k}">{v}</option>' for k,v in GROUPS.items())
nav = ''.join(f'<a href="catalog.html?category={k}">{v}</a>' for k,v in GROUPS.items())
nav = '<nav aria-label="Browse by category"><a href="catalog.html">All projects</a>'+nav+'<a href="catalog.json">Download JSON</a><a href="index.html">Read the guide</a></nav>'
header = (ROOT / 'index.html').read_text().split('<header class="mast">')[1].split('</header>')[0]
ld = {'@context':'https://schema.org','@type':'ItemList','name':'LLM runtime and training catalog','numberOfItems':len(profiles),
      'itemListElement':[{'@type':'ListItem','position':i,'name':p['name'],'url':p['url']} for i,p in enumerate(profiles,1)]}
page = f'''<!doctype html><html lang="en-US"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLM inference and training libraries | {len(profiles)} project guides</title>
<meta name="description" content="Search {len(profiles)} projects for local inference, serving, offloading and training. Compare memory requirements, token speeds, implementation details and setup commands.">
<link rel="canonical" href="{BASE}catalog.html"><link rel="alternate" type="application/json" href="catalog.json">
<link rel="icon" href="assets/favicon.svg"><link rel="stylesheet" href="style.css"><script defer src="guide.js"></script>
<script type="application/ld+json">{json.dumps(ld).replace('<', '&lt;')}</script></head>
<body><a class="skip" href="#main">Skip to catalog</a><header class="mast">{header}</header>
<div class="layout"><aside class="rail"><div class="desktop"><b>Browse projects</b>{nav}</div><details class="mobile"><summary>Browse projects</summary>{nav}</details></aside>
<main id="main"><h1>LLM project catalog</h1><p class="lede">Find a runtime for your hardware. Each project includes setup steps, memory requirements, speed evidence and an explanation of the code.</p>
<p class="fine">Some examples require a workstation or server. File sizes are lower bounds for storage. Check the hardware notes before downloading models or running commands. Use a fresh environment for each project.</p>
<form id="filters" class="filters" hidden><label>Search projects<input type="search" id="q" placeholder="Name, hardware or technique"></label><label>Category<select id="cat"><option value="all">All categories</option>{opts}</select></label><button type="reset">Clear</button></form>
<p id="count" role="status">{len(entries)} projects. Open a name to read its guide.</p>
<section id="entries" aria-label="Project profiles">{''.join(entries)}</section>
<footer class="footer"><a href="#main">Back to search</a> · <a href="index.html">Inference guide</a> · <a href="catalog.json">JSON catalog</a></footer></main></div></body></html>
'''
(ROOT / 'catalog.html').write_text(page)
(ROOT / 'catalog.json').write_text(json.dumps(profiles, ensure_ascii=False, indent=2)+'\n')
print(len(profiles), 'projects,', sum('trace' in p for p in profiles), 'implementation notes')
