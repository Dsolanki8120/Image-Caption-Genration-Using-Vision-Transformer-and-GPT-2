import os, json

DATA_PREP = 'data/prepared'
FEATURE_DIR = 'features/vit'

with open(os.path.join(DATA_PREP, 'records.json')) as f:
    records = json.load(f)

missing = []
for split in ['train', 'val', 'test']:
    for rec in records[split]:
        img_name = rec['image']
        feat_path = os.path.join(FEATURE_DIR, img_name.replace('.jpg', '.npy'))
        if not os.path.exists(feat_path):
            missing.append(img_name)

print(f"Total missing features: {len(missing)}")
print("Example missing files:", missing[:])
