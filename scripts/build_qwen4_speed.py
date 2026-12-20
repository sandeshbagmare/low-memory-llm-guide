"""Render the Qwen4 speed article with the existing site's reading layout."""
from html import escape
import json
from pathlib import Path
import re

import markdown

root = Path(__file__).resolve().parents[1]
url = 'https://sandeshbagmare.github.io/low-memory-llm-guide/qwen4-speed.html'
source = 'https://github.com/sandeshbagmare/low-memory-llm-guide/blob/main/QWEN4-SPEED.md'
title = 'Can Qwen4 reach 200 tokens per second?'
description = ('Source-linked Qwen4 speed evidence: base Macs, M5 Max, MTP, DFlash2, '
               'GPU alternatives and post-fine-tuning benchmarks.')
meta = {'@context': 'https://schema.org', '@type': 'TechArticle', 'headline': title,
        'description': description, 'datePublished': '2026-12-20',
        'dateModified': '2026-12-20',
        'author': {'@type': 'Person', 'name': 'Sandesh Bagmare'},
        'mainEntityOfPage': url}
engine = markdown.Markdown(extensions=['tables', 'fenced_code', 'toc'])
body = engine.convert((root / 'QWEN4-SPEED.md').read_text(encoding='utf-8'))
body = body.replace('<p>', '<p class="lede">', 1).replace('<p>Reviewed', '<p class="stamp">Reviewed')
body = body.replace('<table>', '<div class="scroll" tabindex="0" role="region" aria-label="Scrollable comparison table"><table>')
body = body.replace('</table>', '</table></div>')
items = re.findall(r'<h2 id="([^"]+)">([^<]+)</h2>', body)
anchors = ''.join(f'<a href="#{slug}">{label}</a>' for slug, label in items)
nav = f'<nav aria-label="Article contents">{anchors}<a href="{source}">Markdown on GitHub</a></nav>'
mast = re.search(r'<header class="mast">.*?</header>', (root / 'index.html').read_text(encoding='utf-8'), re.S)[0]
out = f'''<!doctype html>
<html lang="en-US"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} | Inference speed</title>
<meta name="description" content="{description}"><meta name="theme-color" content="#103e32">
<link rel="canonical" href="{url}"><link rel="alternate" type="text/markdown" href="QWEN4-SPEED.md">
<meta property="og:title" content="{escape(title)}"><meta property="og:description" content="{description}">
<meta property="og:type" content="article"><meta property="og:url" content="{url}"><meta name="twitter:card" content="summary">
<link rel="preload" href="assets/newsreader.ttf" as="font" type="font/ttf" crossorigin>
<link rel="icon" href="assets/favicon.svg"><link rel="stylesheet" href="style.css">
<link rel="sitemap" type="application/xml" href="sitemap.xml">
<script type="application/ld+json">{json.dumps(meta)}</script><script defer src="guide.js"></script>
</head><body class="mac speed"><a class="skip" href="#main">Skip to content</a>
{mast}
<div class="layout"><aside class="rail"><div class="desktop"><b>Qwen4 speed guide</b>{nav}</div>
<details class="mobile"><summary>Qwen4 speed guide</summary>{nav}</details></aside>
<main id="main">
{body}
<footer class="footer"><a href="{source}">Read the Markdown source</a> · <a href="index.html">Inference field guide</a> · <a href="catalog.html">Project catalog</a></footer>
</main></div></body></html>
'''
assert items and len(re.findall(r'<h1 ', out)) == 1
for slug in re.findall(r'href="#([^"]*)"', out):
    assert f'id="{slug}"' in out, slug
(root / 'qwen4-speed.html').write_text(out, encoding='utf-8')
