"""Serve Crystal Toolkit scenes for interactive rendering review and export."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs

import dash
from dash import Input, Output, dcc, html
import dash_mp_components as mpc
from camera import camera, resolve_view, style_unit_cell
from native_scene import canonical_scene_identifier, canonical_scene_kind, canonical_scene_label

HERE = Path(__file__).resolve().parent
SCENES = HERE / 'data' / 'ct_scenes'
DEFAULT_SCENE_ID = 'train_Co7Ni5_slab_unit_r080'


def inventory():
    path = SCENES / 'manifest.json'
    if not path.exists():
        return []
    entries = []
    for stored in json.loads(path.read_text())['entries']:
        # Normalize only the in-memory UI view. Original scene files and their
        # source IDs/paths remain unchanged and are read through their manifest.
        entry = dict(stored)
        entry['id'] = canonical_scene_identifier(stored['id'])
        entry['kind'] = canonical_scene_kind(stored['kind'])
        entry['label'] = canonical_scene_label(stored['label'], stored['kind'])
        entries.append(entry)
    return entries


def default_scene_id(entries):
    available = {entry['id'] for entry in entries}
    return DEFAULT_SCENE_ID if DEFAULT_SCENE_ID in available else entries[0]['id'] if entries else None


app = dash.Dash(__name__, title='SCALAR · Crystal Toolkit', assets_folder=str(HERE/'ct_assets'))
app.index_string = '''<!DOCTYPE html><html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>body{margin:0;background:#f3f6f8;color:#263b47;font-family:Arial,sans-serif}.shell{max-width:1260px;margin:24px auto;padding:0 24px}h1{font-size:24px;margin:0 0 8px}p{line-height:1.55;color:#687d88;font-size:14px}.toolbar{display:flex;gap:20px;align-items:center;background:white;padding:18px;border-radius:10px;margin:20px 0}.toolbar>div:first-child{flex:1}.viewer{background:white;border-radius:12px;border:1px solid #dce6eb;overflow:hidden}#render-title{margin:22px 30px 0;font-size:18px}#ct-stage{width:100%;height:650px}#status{font-size:12px;white-space:pre-wrap}a{color:#237e89}.mpc-scene{height:100%}.capture-mode .shell{padding:0;margin:0;max-width:none}.capture-mode .toolbar,.capture-mode header,.capture-mode #status,.capture-mode footer{display:none}.capture-mode .viewer{border:0;border-radius:0}.capture-mode #ct-stage{height:760px}.capture-mode #render-title{display:none}</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>'''


def layout():
    entries = inventory()
    return html.Div([
        dcc.Location(id='url', refresh=False),
        html.Header([html.H1('SCALAR · Crystal Toolkit rendering review'),
                     html.P('Actual Crystal Toolkit WebGL renderer · CrystalNN connectivity · uniform atom radius')]),
        html.Div([
            dcc.Dropdown(id='choice', options=[{'label':x['label'],'value':x['id']} for x in entries],
                         value=default_scene_id(entries),clearable=False),
            dcc.Checklist(id='cell-toggle',options=[{'label':'Unit cell','value':'cell'}],value=[]),
            dcc.Checklist(id='poly-toggle',options=[{'label':'Polyhedra','value':'poly'}],value=['poly']),
        ],className='toolbar'),
        html.Div([
            html.H2(id='render-title'),
            html.Div(mpc.CrystalToolkitScene(
                id='crystal',data={'name':'loading','contents':[]},
                settings={'renderer':'webgl','antialias':True,'transparentBackground':False,
                          'background':'#ffffff','sphereSegments':48,'cylinderSegments':24,
                          'staticScene':True,'zoomToFit2D':True,
                          'extractAxis':True,'secondaryObjectView':False},
                axisView='HIDDEN',sceneSize=700,showControls=False,
                showExpandButton=False,showImageButton=True,showExportButton=False,
                showPositionButton=True,
            ),id='ct-stage'),
        ],className='viewer'),
        html.P(id='status'),
        html.Footer(html.P('Rotate with the mouse. Export uses the Toolkit image button. SCALAR coordinates retain the stored termination.')),
    ],className='shell')


app.layout = layout


@app.callback(Output('choice','value'),Input('url','search'))
def select_from_url(search):
    entries=inventory()
    requested=canonical_scene_identifier(parse_qs((search or '').lstrip('?')).get('scene',[None])[0])
    available={x['id'] for x in entries}
    return requested if requested in available else default_scene_id(entries)


@app.callback(Output('crystal','data'),Output('crystal','customCameraState'),
              Output('render-title','children'),Output('status','children'),
              Output('crystal','showControls'),Input('choice','value'),Input('url','search'))
def load_scene(identifier,search):
    identifier=canonical_scene_identifier(identifier)
    entry=next((e for e in inventory() if e['id']==identifier),None)
    if entry is None:
        return dash.no_update,dash.no_update,'Preparing scenes…','',False
    path=Path(entry['scene_file'])
    if not path.is_absolute():path=SCENES/path
    scene=json.loads(path.read_text())
    description=f"Scene: {entry['id']}\nRenderer: Crystal Toolkit / dash-mp-components WebGL\nGraph: pymatgen CrystalNN; stored scene data and provenance retained."
    query=parse_qs((search or '').lstrip('?'))
    elevation=float(query.get('elev',[90 if entry['kind']=='reference' else 45])[0])
    azimuth=float(query.get('az',[0 if entry['kind']=='reference' else 32])[0])
    metadata=json.loads((SCENES/entry['metadata_file']).read_text())
    view=resolve_view(metadata,elevation,azimuth,query.get('frame',['custom'])[0],float(query.get('yaw',[5])[0]))
    azimuth=view['azimuth_degrees']
    if 'cell_color' in query:
        color=query['cell_color'][0].lstrip('#')
        if len(color)==6 and all(c in '0123456789abcdefABCDEF' for c in color):
            style_unit_cell(scene,'#'+color)
    default_zoom=2.0 if '_slab_' in identifier else 2.7 if entry['kind']=='reference' else 3.6
    zoom=float(query.get('zoom',[default_zoom])[0])
    return scene,camera(elevation,azimuth,zoom),entry['label'],description,'capture' not in query


@app.callback(Output('crystal','toggleVisibility'),Input('cell-toggle','value'),Input('poly-toggle','value'))
def visibility(cell,poly):
    return {'unit_cell':bool(cell),'polyhedra':bool(poly)}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8057);args=parser.parse_args()
    app.run(host='127.0.0.1',port=args.port,debug=False)
