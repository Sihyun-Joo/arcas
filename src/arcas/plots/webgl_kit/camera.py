"""Resolve native orthographic views without changing crystal coordinates."""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def basis(elevation, azimuth):
    e,a=np.deg2rad([elevation,azimuth])
    right=np.array([np.cos(a),-np.sin(a),0.])
    up=np.array([np.sin(a)*np.sin(e),np.cos(a)*np.sin(e),np.cos(e)])
    return right,up,np.cross(right,up)


def camera(elevation=45.,azimuth=32.,zoom=3.6):
    right,up,eye=basis(elevation,azimuth)
    quat=Rotation.from_matrix(np.column_stack([right,up,eye])).as_quat()
    return {'position':dict(zip('xyz',eye*30.)),
            'quaternion':dict(zip('xyzw',quat)),'zoom':float(zoom)}


def resolve_view(metadata, elevation, azimuth, frame='custom', yaw=5.):
    matrix=np.asarray(metadata['rendered_structure']['lattice']['matrix'])
    b=matrix[1]
    if frame=='b_edge':
        if np.max(np.abs(matrix[:2,2]))>1e-7:
            raise ValueError('The b-edge view requires the saved surface-normal frame.')
        azimuth=-float(np.rad2deg(np.arctan2(b[1],b[0])))-yaw
    elif frame!='custom':
        raise ValueError(f'Unknown camera frame: {frame}')
    right,up,eye=basis(elevation,azimuth)
    return {'frame':frame,'elevation_degrees':float(elevation),
            'azimuth_degrees':float(azimuth),'yaw_from_b_normal_degrees':float(yaw) if frame=='b_edge' else None,
            'b_edge_screen_slope_degrees':float(np.rad2deg(np.arctan2(-np.dot(b,up),np.dot(b,right)))),
            'right_up_eye_rows':[right.tolist(),up.tolist(),eye.tolist()]}


def style_unit_cell(scene, color):
    """Set only the native cell-line color; retain its default thin stroke."""
    def visit(node,inside=False):
        if isinstance(node,dict):
            inside=inside or node.get('name')=='unit_cell'
            if inside and node.get('type')=='lines':node['color']=color
            for value in node.values():visit(value,inside)
        elif isinstance(node,list):
            for value in node:visit(value,inside)
    visit(scene)
    return scene
