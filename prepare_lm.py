#!/usr/bin/env python3
"""Generate Linemod dataset files for Oryon evaluation."""
import os, sys, json, pickle
import numpy as np

SRC_DIR = '/datasets/linemod_test_bop19'
DATA_DIR = 'data/lm'
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(f'{DATA_DIR}/fixed_split/test', exist_ok=True)

# ---- models_name.json ----
LM_NAMES = {
    1: ["ape", "grey walking ape", "toy ape figure"],
    2: ["bench vise", "silver vise", "clamp tool"],
    3: ["bowl", "metal bowl", "round container"],
    4: ["camera", "silver slr camera", "photo camera"],
    5: ["can", "red and white can", "soft drink can"],
    6: ["cat", "small cat figurine", "black cat"],
    7: ["cup", "white cup", "ceramic cup"],
    8: ["driller", "black and silver driller", "power tool"],
    9: ["duck", "yellow duck", "rubber duck toy"],
    10: ["eggbox", "cardboard egg box", "egg container"],
    11: ["glue", "yellow glue bottle", "adhesive glue"],
    12: ["holepuncher", "grey hole puncher", "office tool"],
    13: ["iron", "black and silver iron", "clothing iron"],
    14: ["lamp", "red and white lamp", "table lamp"],
    15: ["phone", "black phone", "mobile phone"],
}
with open(f'{DATA_DIR}/models_name.json', 'w') as f:
    json.dump(LM_NAMES, f)

# ---- object_splits.json ----
with open(f'{DATA_DIR}/object_splits.json', 'w') as f:
    json.dump({"all": list(range(1, 16))}, f)

# ---- templates.json (copy from nocs) ----
with open('data/nocs/templates.json') as f:
    templates = json.load(f)
with open(f'{DATA_DIR}/templates.json', 'w') as f:
    json.dump(templates, f)

# ---- Parse all poses ----
from utils.data.lm import get_part_data
poses = get_part_data(SRC_DIR)

# ---- Build per-object image list ----
obj_images = {}
for img_key, obj_dict in poses.items():
    s, i = img_key.split('_')
    for cls_id in obj_dict:
        obj_images.setdefault(int(cls_id), []).append((int(s), int(i)))

# ---- Generate instance pairs ----
np.random.seed(42)
instances = []
annots = {}

for cls_id, img_list in obj_images.items():
    if len(img_list) < 2:
        continue
    
    cls_name = LM_NAMES[cls_id][0]
    n_pairs = min(200, len(img_list))
    
    for _ in range(n_pairs):
        # Pick two random images
        idxs = np.random.choice(len(img_list), 2, replace=False)
        (sa, ia), (sq, iq) = img_list[idxs[0]], img_list[idxs[1]]
        
        # Get camera matrices
        K_a = np.eye(3)
        with open(f'{SRC_DIR}/test/{sa:06d}/scene_camera.json') as f:
            cam = json.load(f)[str(ia)]['cam_K']
            K_a = np.array([[cam[0],0,cam[2]],[0,cam[4],cam[5]],[0,0,1]])
        K_q = np.eye(3)
        with open(f'{SRC_DIR}/test/{sq:06d}/scene_camera.json') as f:
            cam = json.load(f)[str(iq)]['cam_K']
            K_q = np.array([[cam[0],0,cam[2]],[0,cam[4],cam[5]],[0,0,1]])
        
        # Get absolute poses (in meters)
        pose_a = poses[f'{sa}_{ia}'][str(cls_id)]['pose']  # world→cam
        pose_q = poses[f'{sq}_{iq}'][str(cls_id)]['pose']
        
        rel_pose = np.linalg.inv(pose_q) @ pose_a  # cam_a → cam_q
        
        # Instance list entry
        instances.append(f'test, {sa} {ia}, {sq} {iq}, {cls_id}')
        
        # Generate correspondences by projecting model to both images
        try:
            pts_path = f'{SRC_DIR}/models/obj_{cls_id:06d}.ply'
            from plyfile import PlyData
            pcd = PlyData.read(pts_path)
            pts = np.array([pcd['vertex']['x'], pcd['vertex']['y'], pcd['vertex']['z']]).T / 1000.  # mm → m
            
            # Project model to anchor image
            pa = K_a @ (pose_a[:3,:3] @ pts.T + pose_a[:3,3:4])
            ya, xa = pa[1] / (pa[2] + 1e-6), pa[0] / (pa[2] + 1e-6)
            
            # Project model to query image
            pq = K_q @ (pose_q[:3,:3] @ pts.T + pose_q[:3,3:4])
            yq, xq = pq[1] / (pq[2] + 1e-6), pq[0] / (pq[2] + 1e-6)
            
            # Filter points visible in both images (within image bounds)
            H, W = 480, 640
            valid = (ya > 0) & (ya < H) & (xa > 0) & (xa < W) & \
                    (yq > 0) & (yq < H) & (xq > 0) & (xq < W)
            corrs = np.stack([ya[valid], xa[valid], yq[valid], xq[valid]], axis=1)
            
            if len(corrs) > 10:
                annot_key = f'{sa}_{ia}_{sq}_{iq}_{cls_id}_{cls_name}'
                annots[annot_key] = {
                    'gt': rel_pose,
                    'corrs': corrs[:500]
                }
        except Exception as e:
            continue  # Skip broken model files

# Cap at 2000 total
if len(instances) > 2000:
    idxs = np.random.choice(len(instances), 2000, replace=False)
    instances = [instances[i] for i in idxs]

# Save
with open(f'{DATA_DIR}/fixed_split/test/instance_list.txt', 'w') as f:
    f.write('\n'.join(instances) + '\n')

with open(f'{DATA_DIR}/fixed_split/test/annots.pkl', 'wb') as f:
    pickle.dump(annots, f)

# tracked.txt — first 20 instances
with open(f'{DATA_DIR}/fixed_split/test/tracked.txt', 'w') as f:
    f.write('\n'.join(instances[:min(20, len(instances))]) + '\n')

print(f'Generated:')
print(f'  instance_list: {len(instances)} pairs')
print(f'  annots: {len(annots)} entries')
print(f'  tracked: {min(20, len(instances))} entries')
print('Done!')
