import sys,re,html
s=open(sys.argv[1],encoding='utf8',errors='ignore').read()
s=re.sub(r'(?s)<(script|style|annotation-xml|svg|nav)\b.*?</\1>',' ',s)
s=re.sub(r'(?s)<math\b[^>]*alttext="([^"]*)".*?</math>',r' \1 ',s)
s=re.sub(r'</t[dh]>',' | ',s); s=re.sub(r'</tr>|</p>|</h\d>|<br[^>]*>|</figcaption>|</li>','\n',s)
s=html.unescape(re.sub(r'<[^>]+>','',s))
s='\n'.join(re.sub(r'[ \t]+',' ',l).strip() for l in s.split('\n'))
# join table rows
s=re.sub(r'\n+(\|)',r' \1',s); s=re.sub(r'\n{2,}','\n',s)
sys.stdout.write(s)
