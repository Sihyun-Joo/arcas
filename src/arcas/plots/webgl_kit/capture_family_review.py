"""Fast native CT slab previews; separate from publication-mesh captures.

Uses the original CrystalToolkitScene 48/24 tessellation and 700 CSS-pixel
canvas at DPR2. The PNG call is exactly the renderer operation used by the
official setPngData: renderScene(), then renderer.domElement.toDataURL().
It avoids the large imageData Dash round trip and its scheduled second render.
Visible native mesh bounds pre-fit zoom before the first PNG; atom positions,
radii, VESTA colors, native lighting and approved camera orientation are kept.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from PIL import Image, ImageChops
from playwright.async_api import TimeoutError as PlaywrightTimeoutError, async_playwright

CODE = Path(__file__).resolve().parent
DATA = CODE / 'data'
FIGURE1_CODE = CODE.parents[1] / 'figure1' / 'code'
PRESET = 'review'

FIND_NATIVE = """() => {
  const canvas=document.querySelector('canvas');
  for(let el=canvas;el;el=el.parentElement){
    const key=Object.keys(el).find(k=>k.startsWith('__reactFiber'));if(!key)continue;
    let f=el[key],depth=0;
    while(f&&depth++<25){let h=f.memoizedState,limit=0;
      while(h&&limit++<40){const v=h.memoizedState?.current;
        if(v&&v.renderer?.domElement===canvas&&v.camera){window.__ct=v;return true;}
        h=h.next;
      }f=f.return;
    }
  }return false;
}"""

PREFIT_NATIVE = """() => {
  const s=window.__ct,c=s.camera;
  s.scene.updateMatrixWorld(true);c.updateMatrixWorld(true);
  let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity,meshes=0;
  const p=c.position.clone();
  function include(x,y){minX=Math.min(minX,x);maxX=Math.max(maxX,x);
    minY=Math.min(minY,y);maxY=Math.max(maxY,y);}
  function visit(o){
    if(o.visible===false)return;
    if(o.geometry){
      const g=o.geometry;meshes++;
      if(g.type==='SphereBufferGeometry'||g.type==='SphereGeometry'){
        if(!g.boundingSphere)g.computeBoundingSphere();
        const center=g.boundingSphere.center;
        p.copy(center).applyMatrix4(o.matrixWorld).project(c);
        const x=p.x,y=p.y,rad=g.boundingSphere.radius;
        // Orthographic projection is affine; the projected sphere radii are
        // the norms of the x/y rows of its local-to-NDC transform.
        const m=c.projectionMatrix.clone().multiply(c.matrixWorldInverse).multiply(o.matrixWorld).elements;
        const rx=rad*Math.hypot(m[0],m[4],m[8]),ry=rad*Math.hypot(m[1],m[5],m[9]);
        include(x-rx,y-ry);include(x+rx,y+ry);
      }else{
        if(!g.boundingBox)g.computeBoundingBox();
        const b=g.boundingBox;
        if(b)for(const x of [b.min.x,b.max.x])for(const y of [b.min.y,b.max.y])for(const z of [b.min.z,b.max.z]){
          p.set(x,y,z).applyMatrix4(o.matrixWorld).project(c);include(p.x,p.y);
        }
      }
    }
    for(const child of o.children||[])visit(child);
  }
  visit(s.scene);
  if(!meshes||!Number.isFinite(minX))throw Error('No visible native geometry');
  const ratio=Math.min(1.7/(maxX-minX),1.7/(maxY-minY),
    .92/Math.max(Math.abs(minX),Math.abs(maxX)),.92/Math.max(Math.abs(minY),Math.abs(maxY)));
  c.zoom*=ratio;c.updateProjectionMatrix();
  return {visible_geometry_objects:meshes,ndc_bounds:[minX,minY,maxX,maxY],zoom_factor:ratio};
}"""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def family_matches(entry, choices):
    if not choices:
        return True
    names = {entry.get('family_id', '')}
    names.update(b.get('family_id', '') for b in entry.get('family_bindings', []))
    return any(name == choice or name.startswith(choice + '_') for name in names for choice in choices)


def scene_path(args, entry, key):
    path = Path(entry[key])
    return path if path.is_absolute() else args.scene_dir / path


def requested_camera(args, entry, metadata=None):
    metadata = metadata or json.loads(scene_path(args, entry, 'metadata_file').read_text())
    selected = {**metadata.get('review_camera', {}), **entry.get('review_camera', {})}
    defaults = {'elevation':16, 'frame':'b_edge', 'yaw':5, 'azimuth':0}
    return {key:getattr(args, key, None) if getattr(args, key, None) is not None
            else selected.get(key, value) for key, value in defaults.items()}


def camera_request_matches(existing, wanted):
    # Before azimuth was configurable, every capture supplied az=0. Preserve
    # those legacy records and PNGs without rewriting their metadata.
    recorded = {'azimuth':0, **existing.get('camera', {})}
    return all(recorded.get(key) == value for key, value in wanted.items())


async def capture(context, entry, args):
    started = time.monotonic()
    page = await context.new_page()
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    sid = entry['id']
    assert digest(scene_path(args, entry, 'scene_file')) == entry['scene_sha256']
    metadata = json.loads(scene_path(args, entry, 'metadata_file').read_text())
    chosen = requested_camera(args, entry, metadata)
    query = dict(scene=sid, capture=1, elev=chosen['elevation'], az=chosen['azimuth'], zoom=1,
                 frame=chosen['frame'], yaw=chosen['yaw'], cell_color=args.cell_color)  # ARCAS modification: original is fixed at '102332'
    try:
        await page.goto(f'http://127.0.0.1:{args.port}/?' + urlencode(query), wait_until='domcontentloaded', timeout=90000)
        await page.wait_for_function("s=>document.querySelector('#status')?.textContent.startsWith('Scene: '+s)", arg=sid, timeout=90000)
        await page.wait_for_function(FIND_NATIVE, timeout=90000)
        await page.evaluate("document.body.classList.add('capture-mode')")
        # The URL's native customCameraState effect must finish before fitting.
        sys.path.insert(0, str(args.figure1_code.resolve()))
        from camera import camera, resolve_view
        view = resolve_view(metadata, chosen['elevation'], chosen['azimuth'], chosen['frame'], chosen['yaw'])
        expected = camera(chosen['elevation'], view['azimuth_degrees'], 1)
        await page.wait_for_function("""expected=>{
          const c=window.__ct.camera;
          return Object.entries(expected.position).every(([k,v])=>Math.abs(c.position[k]-v)<1e-7)
            &&Object.entries(expected.quaternion).every(([k,v])=>Math.abs(c.quaternion[k]-v)<1e-7);
        }""", arg=expected, timeout=60000)
        await page.wait_for_timeout(250)
        settings = await page.evaluate("()=>({sphere:window.__ct.settings.sphereSegments,cylinder:window.__ct.settings.cylinderSegments,width:document.querySelector('canvas').width,height:document.querySelector('canvas').height,cell:window.__ct.scene.getObjectByName('unit_cell')?.visible,poly:window.__ct.scene.getObjectByName('polyhedra')?.visible})")
        assert settings['sphere'] == 48 and settings['cylinder'] == 24, settings
        assert settings['width'] == settings['height'] == 1400, settings
        assert settings['cell'] is True and settings['poly'] is not True, settings
        ready_seconds = time.monotonic() - started
        prefit = await page.evaluate(PREFIT_NATIVE)
        png_passes = []
        for index in range(3):
            pass_start = time.monotonic()
            # These are the same two rendering/export calls in CT setPngData.
            # No reimplementation of atoms, lighting or the WebGL renderer.
            encoded = await page.evaluate("()=>{const s=window.__ct;s.renderScene();return s.renderer.domElement.toDataURL('image/png');}")
            img = Image.open(io.BytesIO(base64.b64decode(encoded.split(',', 1)[1]))).convert('RGB')
            bounds = ImageChops.difference(img, Image.new('RGB', img.size, 'white')).getbbox()
            if not bounds:
                raise ValueError('Empty native render: ' + sid)
            png_passes.append(time.monotonic() - pass_start)
            width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
            ratio = min(img.width * .85 / width, img.height * .85 / height)
            margin = min(bounds[0], bounds[1], img.width - bounds[2], img.height - bounds[3])
            if margin < 8:
                ratio = min(ratio, .7)
            if index == 2 or (margin > 6 and abs(ratio - 1) < .04):
                break
            # The next PNG provides the only needed render after zoom changes.
            await page.evaluate("r=>{const c=window.__ct.camera;c.zoom*=r;c.updateProjectionMatrix();}", ratio)
        assert margin > 6, (sid, bounds)
        crop = [max(0, bounds[0]-24), max(0, bounds[1]-24), min(img.width, bounds[2]+24), min(img.height, bounds[3]+24)]
        output = args.output / f'{sid}.png'
        if output.exists():
            raise FileExistsError(f'Refusing to overwrite an existing PNG: {output}')
        img.crop(crop).save(output)
        native = await page.evaluate("""()=>({position:window.__ct.camera.position.toArray(),
          quaternion:window.__ct.camera.quaternion.toArray(),zoom:window.__ct.camera.zoom,
          camera_type:window.__ct.camera.type,canvas:[document.querySelector('canvas').width,document.querySelector('canvas').height],
          frustum:{left:window.__ct.camera.left,right:window.__ct.camera.right,top:window.__ct.camera.top,bottom:window.__ct.camera.bottom,near:window.__ct.camera.near,far:window.__ct.camera.far},
          pixels_per_A:{x:document.querySelector('canvas').width*window.__ct.camera.zoom/(window.__ct.camera.right-window.__ct.camera.left),y:document.querySelector('canvas').height*window.__ct.camera.zoom/(window.__ct.camera.top-window.__ct.camera.bottom)},
          sphere_segments:window.__ct.settings.sphereSegments,cylinder_segments:window.__ct.settings.cylinderSegments,
          render_info:window.__ct.renderer.info.render})""")
        # Keep the geometric cell center, not the occupied-atom bounding-box
        # center, so sparse and dense top motifs align in a common footprint.
        cell_center = [sum(row[axis] for row in metadata['rendered_structure']['lattice']['matrix'])/2
                       for axis in range(3)]
        native['unit_cell_center_projection'] = await page.evaluate("""center=>{
          const s=window.__ct,c=s.camera,cell=s.scene.getObjectByName('unit_cell');
          s.scene.updateMatrixWorld(true);c.updateMatrixWorld(true);
          const world=c.position.clone().fromArray(center);
          if(cell)world.applyMatrix4(cell.matrixWorld);
          const ndc=world.clone().project(c),canvas=s.renderer.domElement;
          return {world_A:world.toArray(),ndc:ndc.toArray(),
            canvas_pixel:[(ndc.x+1)*canvas.width/2,(1-ndc.y)*canvas.height/2],
            unit_cell_group_translation_A:cell?.position.toArray(),
            controls_target_A:s.controls?.target?.toArray(),scene_position_A:s.scene.position.toArray(),
            default_zoom:s.settings.defaultZoom};
        }""", cell_center)
        assert native['camera_type'] == 'OrthographicCamera'
        for actual, wanted in zip(native['position'], expected['position'].values()):
            assert abs(actual - wanted) < 1e-7
        for actual, wanted in zip(native['quaternion'], expected['quaternion'].values()):
            assert abs(actual - wanted) < 1e-7
        assert not errors, errors
        record = {**entry, 'preset': PRESET, 'png': str(output), 'sha256': digest(output),
            'camera': {**chosen, 'resolved':view, 'native':native},
            'crop':crop, 'nonwhite_bounds':bounds, 'size':list(img.crop(crop).size),
            'capture':'Official CT WebGL renderScene + native canvas PNG, DPR2, no upscale; native 48/24 review mesh',
            'polyhedra':False, 'cell_color':'#'+args.cell_color, 'page_errors':errors,
            'native_prefit':prefit, 'timing_seconds':{'page_and_native_scene':ready_seconds,
                'png_passes':png_passes, 'total':time.monotonic()-started}}
        print(json.dumps({'ready':sid, 'preset':PRESET, 'png':str(output), 'seconds':record['timing_seconds'], 'size':record['size']}), flush=True)
        return record
    except PlaywrightTimeoutError:
        try:
            status = await page.locator('#status').inner_text(timeout=1500)
        except Exception:
            status = None
        print(json.dumps({'timeout_scene':sid,'last_status':status,'page_errors':errors}),flush=True)
        raise
    finally:
        await page.close()


async def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / 'manifest.json'
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    done = previous.get('entries', [])
    if previous and previous.get('preset') != PRESET:
        raise ValueError('Choose a separate review output directory; existing manifest has another preset.')
    if any(entry.get('preset') != PRESET for entry in done):
        raise ValueError('Existing files are not review captures; refusing to mix or overwrite.')
    known = {entry['id']:entry for entry in done}
    entries = json.loads((args.scene_dir / 'manifest.json').read_text())['entries']
    if args.only:
        lookup = {entry['id']:entry for entry in entries}
        entries = [lookup[identifier] for identifier in args.only if identifier in lookup]
    captured = 0
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(executable_path=shutil.which('google-chrome') or shutil.which('chromium'), headless=True,
            args=['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-webgl','--ignore-gpu-blocklist'])
        context = await browser.new_context(viewport={'width':1200, 'height':900}, device_scale_factor=2)
        for entry in entries:
            if not entry.get('active_in_current_family_manifest', True) or not family_matches(entry, args.families):
                continue
            if args.only and entry['id'] not in args.only:
                continue
            if entry['id'] in known:
                existing = known[entry['id']]
                if existing.get('scene_sha256') != entry.get('scene_sha256'):
                    raise ValueError('Source scene changed; choose a new output directory: ' + entry['id'])
                wanted = requested_camera(args, entry)
                if not camera_request_matches(existing, wanted):
                    raise ValueError('Camera differs from existing capture; choose a separate view output directory: ' + entry['id'])
                if not Path(existing['png']).exists() or digest(existing['png']) != existing['sha256']:
                    raise ValueError('Existing review PNG is missing or changed: ' + entry['id'])
                continue
            for attempt in range(3):
                try:
                    record = await capture(context, entry, args)
                    break
                except PlaywrightTimeoutError:
                    # A Dash/WebGL scene can occasionally fail to become ready.
                    # Retry a fresh page only before any PNG has been written.
                    if attempt == 2 or (args.output/f'{entry["id"]}.png').exists():
                        raise
                    print(json.dumps({'retry_scene':entry['id'],'attempt':attempt+2,
                        'reason':'Native scene readiness timeout; existing PNGs unchanged.'}),flush=True)
            done.append(record)
            atomic_json(manifest, {'status':'family_candidate_review', 'preset':PRESET,
                'scene_manifest':str(args.scene_dir/'manifest.json'),
                'native_tessellation':{'sphere_segments':48, 'cylinder_segments':24},
                'device_pixel_ratio':2, 'new_energy_evaluations':0, 'entries':done})
            captured += 1
            if args.limit and captured >= args.limit:
                break
        await browser.close()


def serve(args):
    sys.path.insert(0, str(args.figure1_code.resolve()))
    import native_app
    from werkzeug.serving import make_server
    native_app.SCENES = args.scene_dir.resolve()
    original_layout = native_app.layout

    def review_layout():
        tree = original_layout()
        # The reused review app's original hard-coded dropdown default is not
        # a member of arbitrary batch inventories. Start on the URL's actual
        # scene to avoid an initial callback racing a different/invalid scene.
        from flask import has_request_context, request
        available = [entry['id'] for entry in native_app.inventory()]
        initial = available[0] if available else None
        if has_request_context():
            requested = request.args.get('scene') or parse_qs(
                urlparse(request.referrer or '').query).get('scene',[None])[0]
            if requested in available:
                initial = requested
        def visit(component):
            identifier = getattr(component, 'id', None)
            if identifier == 'choice':
                component.value = initial
            elif identifier == 'crystal':
                component.settings = {**component.settings, 'sphereSegments':48, 'cylinderSegments':24}
                component.toggleVisibility = {'unit_cell':True, 'polyhedra':False}
            elif identifier == 'cell-toggle':
                component.value = ['cell']
            elif identifier == 'poly-toggle':
                component.value = []
            children = getattr(component, 'children', [])
            for child in children if isinstance(children, list) else [children]:
                if hasattr(child, 'children') or getattr(child, 'id', None):
                    visit(child)
        visit(tree)
        return tree

    native_app.app.layout = review_layout
    native_app.app.validation_layout = review_layout()
    server = make_server('127.0.0.1', args.port, native_app.app.server, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, default=DATA/'family_scenes')
    parser.add_argument('--output', type=Path, default=CODE.parent/'elements'/'families'/'native_review')
    parser.add_argument('--families', nargs='*', default=['01', '06'])
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--limit', type=int, default=0, help='Maximum new captures; zero means no limit.')
    parser.add_argument('--port', type=int, default=8068)
    parser.add_argument('--elevation', type=float, help='Override entry review_camera elevation (default 16 degrees).')
    parser.add_argument('--frame', choices=['b_edge','custom'], help='Override entry review_camera frame (default b_edge).')
    parser.add_argument('--yaw', type=float, help='Override entry review_camera yaw (default 5 degrees).')
    parser.add_argument('--azimuth', type=float, help='Custom-frame azimuth in degrees (default 0; ignored by b_edge orientation).')
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--figure1-code', type=Path, default=FIGURE1_CODE)
    # ARCAS addition (2026-12-01): the cell line color is taken from render.yaml's cell_color.
    # The default is the original kit's value. native_app silently ignores incorrect colors, so
    # here we first verify if it is a six-digit hex color.
    parser.add_argument('--cell-color', default='102332',
                        help='ARCAS: unit-cell line color as six hex digits without #.')
    args = parser.parse_args()
    if len(args.cell_color) != 6 or any(c not in '0123456789abcdefABCDEF' for c in args.cell_color):
        parser.error('--cell-color must be six hex digits without #')
    args.scene_dir = args.scene_dir.resolve()
    args.output = args.output.resolve()
    args.figure1_code = args.figure1_code.resolve()
    server = serve(args) if args.serve else None
    try:
        asyncio.run(main(args))
    finally:
        if server:
            server.shutdown()
