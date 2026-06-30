import os, sys, json, pickle
import numpy as np
from PIL import Image
from os.path import join
from plyfile import PlyData
from typing import Tuple, Optional, List
import scipy.io

SRC_DIR = '/datasets/ycb'

# Fixed camera intrinsics for YCB-Video
K_YCB = np.array([[1066.778, 0, 312.9869],
                   [0, 1067.487, 241.3109],
                   [0, 0, 1]])

# Map cls_index (from meta.mat) to model folder name
CLS_TO_MODEL = {
    1: '002_master_chef_can', 2: '003_cracker_box', 3: '004_sugar_box',
    4: '005_tomato_soup_can', 5: '006_mustard_bottle', 6: '007_tuna_fish_can',
    7: '008_pudding_box', 8: '009_gelatin_box', 9: '010_potted_meat_can',
    10: '011_banana', 11: '019_pitcher_base', 12: '021_bleach_cleanser',
    13: '024_bowl', 14: '025_mug', 15: '035_power_drill',
    16: '036_wood_block', 17: '037_scissors', 18: '040_large_marker',
    19: '051_large_clamp', 20: '052_extra_large_clamp', 21: '061_foam_brick',
}
CLS_NAMES = {
    1: ['master chef can', 'tin can', 'metal container'],
    2: ['cracker box', 'cardboard box', 'red and blue box'],
    3: ['sugar box', 'white box', 'food box'],
    4: ['tomato soup can', 'red can', 'canned food'],
    5: ['mustard bottle', 'yellow bottle', 'condiment bottle'],
    6: ['tuna fish can', 'small can', 'canned tuna'],
    7: ['pudding box', 'yellow box', 'dessert box'],
    8: ['gelatin box', 'blue box', 'snack box'],
    9: ['potted meat can', 'small tin', 'meat can'],
    10: ['banana', 'yellow banana', 'fruit'],
    11: ['pitcher base', 'white pitcher', 'plastic pitcher'],
    12: ['bleach cleanser', 'white bottle', 'cleaning bottle'],
    13: ['bowl', 'white bowl', 'plastic bowl'],
    14: ['mug', 'brown mug', 'coffee mug'],
    15: ['power drill', 'black drill', 'cordless drill'],
    16: ['wood block', 'brown block', 'wooden block'],
    17: ['scissors', 'metal scissors', 'cutting tool'],
    18: ['large marker', 'orange marker', 'pen'],
    19: ['large clamp', 'metal clamp', 'clamping tool'],
    20: ['extra large clamp', 'large clamp', 'big clamp'],
    21: ['foam brick', 'pink brick', 'foam block'],
}


def get_camera() -> np.ndarray:
    return K_YCB.copy()


def get_part_data() -> dict:
    '''Parse all poses from meta.mat files across all scenes. Cached to disk.'''
    cache_path = f'{SRC_DIR}/part_data.pkl'
    if os.path.exists(cache_path):
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    
    new_data = {}
    data_dir = f'{SRC_DIR}/data'
    scenes = sorted([s for s in os.listdir(data_dir) if os.path.isdir(f'{data_dir}/{s}')])
    print(f'Parsing {len(scenes)} scenes...', end='', flush=True)
    
    for si, scene in enumerate(scenes):
        if si % 20 == 0:
            print(f'{si}...', end='', flush=True)
        scene_dir = f'{data_dir}/{scene}'
        for fname in sorted(os.listdir(scene_dir)):
            if not fname.endswith('-meta.mat'):
                continue
            img_id = int(fname.split('-')[0])
            try:
                mat = scipy.io.loadmat(f'{scene_dir}/{fname}')
                cids = mat['cls_indexes'].flatten().astype(int)
                poses = mat['poses']
                sc = int(scene)
                for i, cid in enumerate(cids):
                    if cid not in CLS_TO_MODEL:
                        continue
                    try:
                        # poses shape is (3, 4, N_objects) — always
                        # poses[:, :, i] gives (3, 4) = [R|t] for object i
                        pm = poses[:, :, i]
                    except (IndexError, ValueError):
                        continue
                    pose_4x4 = np.vstack([pm, [[0, 0, 0, 1]]])
                    item = {'pose': pose_4x4, 'cls_id': cid, 'mask_idx': cid, 'box': [0, 0, 640, 480]}
                    new_data.setdefault(f'{sc}_{img_id}', {})[str(cid)] = item
            except Exception:
                continue
    
    print(f' done. Parsed {len(new_data)} images.')
    with open(cache_path, 'wb') as f:
        pickle.dump(new_data, f)
    return new_data


def get_item_metadata(pose_annots, scene_id, img_id, cls_id=None):
    img_annots = pose_annots.get(f'{scene_id}_{img_id}', {})
    cls_ids, mask_ids, cls_names, cls_descs, poses, boxes = [], [], [], [], [], []
    for obj_id_str, obj_data in img_annots.items():
        oid = int(obj_id_str)
        if cls_id is not None and oid != cls_id:
            continue
        cls_ids.append(oid)
        mask_ids.append(oid)
        if oid in CLS_NAMES:
            cls_names.append(CLS_NAMES[oid][0])
            cls_descs.append(CLS_NAMES[oid][1:])
        else:
            cls_names.append(f'object_{oid}')
            cls_descs.append([''])
        poses.append(obj_data['pose'])
        boxes.append(obj_data['box'])
    return {'cls_ids': cls_ids, 'mask_ids': mask_ids, 'cls_names': cls_names,
            'cls_descs': cls_descs, 'poses': poses, 'boxes': boxes}


def get_item_data(pose_annots, scene_id, img_id, cls_id=None, mask_type='oracle'):
    metadata = get_item_metadata(pose_annots, scene_id, img_id, cls_id)
    base = f'{SRC_DIR}/data/{scene_id:04d}/{img_id:06d}'
    img = np.array(Image.open(f'{base}-color.png').convert('RGB'))
    if mask_type == 'oracle':
        mask = np.array(Image.open(f'{base}-label.png'))
    else:
        mask = mask = np.zeros_like(img[:, :, 0])
    depth = np.array(Image.open(f'{base}-depth.png')).astype(np.float32) / 10.0
    return {
        'rgb': img, 'mask': mask, 'depth': depth,
        'metadata': metadata,
        'instance_id': f'{scene_id} {img_id} {cls_id}',
    }


def load_obj_model(folder: str) -> dict:
    """Load 3D model from textured_simple.obj, return pts/faces/normals in mm."""
    obj_path = f'{SRC_DIR}/models/{folder}/textured_simple.obj'
    xyz_path = f'{SRC_DIR}/models/{folder}/points.xyz'
    if os.path.exists(obj_path):
        verts, normals, faces = [], [], []
        with open(obj_path) as f:
            for line in f:
                if line.startswith('v '):
                    parts = line.strip().split()
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('vn '):
                    parts = line.strip().split()
                    normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('f '):
                    idxs = [int(p.split('/')[0]) - 1 for p in line.strip().split()[1:]]
                    if len(idxs) == 3:
                        faces.append(idxs)
        verts = np.array(verts, dtype=np.float64) * 1000.0  # m -> mm
        faces = np.array(faces, dtype=np.uint32)
        if len(normals) == len(verts):
            normals = np.array(normals, dtype=np.float64)
        else:
            normals = np.zeros((len(verts), 3), dtype=np.float64)
        return {'pts': verts, 'faces': faces, 'normals': normals}
    elif os.path.exists(xyz_path):
        pts = np.loadtxt(xyz_path)
        return {'pts': pts * 1000, 'faces': np.zeros((0, 3), dtype=np.uint32),
                'normals': np.zeros((0, 3))}
    return None


def get_obj_data():
    models, diams, syms = {}, {}, {}
    for cid, folder in CLS_TO_MODEL.items():
        model = load_obj_model(folder)
        if model is None:
            continue
        models[cid] = model
        diams[cid] = np.linalg.norm(model['pts'].max(0) - model['pts'].min(0))
        syms[cid] = [{'R': np.eye(3, 3), 't': np.zeros((3, 1))}]  # identity symmetry
    return models, diams, syms
