"""Inline web/engine.js into web/app.template.html -> web/index.html (single self-contained page)."""
import os
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'web')
tpl = open(os.path.join(d, 'app.template.html')).read()
eng = open(os.path.join(d, 'engine.js')).read()
assert '</script' not in eng
open(os.path.join(d, 'index.html'), 'w').write(tpl.replace('/*ENGINE*/', eng))
print('web/index.html written,', len(tpl) + len(eng), 'bytes')
