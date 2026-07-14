from app import app
from flask import render_template
import os

print('root_path:', app.root_path)
print('template_folder:', app.template_folder)
print('templates dir exists:', os.path.isdir(os.path.join(app.root_path, 'templates')))
print('listing templates dir:')
for p in os.listdir(os.path.join(app.root_path, 'templates')):
    print(' -', p)

# Directly read the file to confirm it's non-empty
fp = os.path.join(app.root_path, 'templates', 'index.html')
with open(fp, 'r', encoding='utf-8') as f:
    raw = f.read()
print('index.html file len:', len(raw))
print('index.html start:', raw[:200])

with app.app_context():
    try:
        rendered = render_template('index.html')
        print('len:', len(rendered))
        print('start:\n', rendered[:500])
    except Exception as e:
        print('render error:', e)
