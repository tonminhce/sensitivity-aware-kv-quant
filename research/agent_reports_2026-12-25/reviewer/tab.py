import sys,re,html
t=sys.stdin.read()
for cap in sys.argv[1:]:
    for m in re.finditer(r'<figure[^>]*class="[^"]*ltx_table[^"]*".*?</figure>',t,re.S):
        s=m.group(0)
        c=re.search(r'<figcaption.*?</figcaption>',s,re.S)
        c=html.unescape(re.sub(r'<[^>]+>','',c.group(0))) if c else ''
        if c.strip().startswith(cap):
            print('##',c.strip()[:500])
            for r in re.findall(r'<tr.*?</tr>',s,re.S):
                cells=[re.sub(r'\s+',' ',html.unescape(re.sub(r'<annotation.*?</annotation>|<[^>]+>','',x))).strip() for x in re.findall(r'<t[dh].*?</t[dh]>',r,re.S)]
                print(' | '.join(cells))
