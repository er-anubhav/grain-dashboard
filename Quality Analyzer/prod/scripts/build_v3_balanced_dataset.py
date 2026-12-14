import os, sys, csv, json, random, tarfile, shutil
import cv2
import numpy as np
import pandas as pd
import paramiko
from PIL import Image

random.seed(42)
np.random.seed(42)

OUT_ROOT = r"D:\RiceCropAnalyzer\prod\dataset_v3_balanced"
RAW_DIR = os.path.join(OUT_ROOT, "raw_crops")
BAL_DIR = os.path.join(OUT_ROOT, "balanced_splits")
HITL_DIR = os.path.join(OUT_ROOT, "hitl_review_anubatch009")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(BAL_DIR, exist_ok=True)
os.makedirs(HITL_DIR, exist_ok=True)

TARGET_TRAIN = 1150  # target ~1,000-1,200 per class
WHOLE_CAP = 1200


def pull_purified_splits():
    csv_local = os.path.join(OUT_ROOT, "purified_8class_splits.csv")
    tar_local = os.path.join(OUT_ROOT, "purified_crops.tar.gz")

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect("10.140.54.187", username="test", password="root123")

    if not os.path.exists(tar_local):
        print("Packing purified_8class_splits crops on 10.140.54.187...", flush=True)
        pack_cmd = """/home/test/venv_yolo/bin/python -c "
import tarfile, pandas as pd, os
df = pd.read_csv('/home/test/experiments/datasets/purified_8class_splits.csv')
with tarfile.open('/tmp/purified_crops.tar.gz', 'w:gz') as tar:
    for p in df['filepath'].unique():
        if os.path.exists(p):
            tar.add(p, arcname=os.path.relpath(p, '/home/test/experiments/datasets'))
print('Packed', len(df['filepath'].unique()), 'files')
" """
        stdin, stdout, stderr = client.exec_command(pack_cmd)
        rc = stdout.channel.recv_exit_status()
        print("Pack output:", stdout.read().decode().strip(), stderr.read().decode().strip())
        assert rc == 0

        sftp = client.open_sftp()
        sftp.get("/home/test/experiments/datasets/purified_8class_splits.csv", csv_local)
        print("Downloading purified_crops.tar.gz...", flush=True)
        sftp.get("/tmp/purified_crops.tar.gz", tar_local)
        sftp.close()
        client.exec_command("rm -f /tmp/purified_crops.tar.gz")

    client.close()

    if not os.listdir(RAW_DIR):
        print("Extracting purified_crops.tar.gz...", flush=True)
        with tarfile.open(tar_local, "r:gz") as tar:
            tar.extractall(RAW_DIR)
    return csv_local


def geom_augment(img_bgr, variant_idx):
    """Pure geometric transforms (rotations/flips) with ZERO color/brightness changes."""
    if variant_idx == 0:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    elif variant_idx == 1:
        return cv2.rotate(img_bgr, cv2.ROTATE_180)
    elif variant_idx == 2:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif variant_idx == 3:
        return cv2.flip(img_bgr, 1)
    elif variant_idx == 4:
        return cv2.flip(img_bgr, 0)
    else:
        h, w = img_bgr.shape[:2]
        angle = [45, 135, 225, 315][(variant_idx - 5) % 4]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        return cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def main():
    csv_local = pull_purified_splits()
    df = pd.read_csv(csv_local)

    # Map remote filepath -> local extracted path
    def to_local(p):
        rel = p.replace("/home/test/experiments/datasets/", "").lstrip("/").replace("/", os.sep)
        return os.path.join(RAW_DIR, rel)

    df["local_path"] = df["filepath"].apply(to_local)
    df = df[df["local_path"].apply(os.path.exists)].copy()

    balanced_rows = []
    summary = {}

    for split in ["train", "val", "test"]:
        sdf = df[df["split"] == split]
        split_dir = os.path.join(BAL_DIR, split)
        os.makedirs(split_dir, exist_ok=True)
        summary[split] = {}

        for cls_name, cdf in sdf.groupby("label_name"):
            cls_dir = os.path.join(split_dir, cls_name)
            os.makedirs(cls_dir, exist_ok=True)
            records = cdf.to_dict(orient="records")

            if split != "train":
                # Keep val & test 100% untouched
                for r in records:
                    dst = os.path.join(cls_dir, os.path.basename(r["local_path"]))
                    if not os.path.exists(dst):
                        shutil.copy2(r["local_path"], dst)
                    r_new = dict(r)
                    r_new["balanced_path"] = dst
                    r_new["is_aug"] = 0
                    balanced_rows.append(r_new)
                summary[split][cls_name] = len(records)
                continue

            # Train split: cap whole, geometry-augment rare classes
            if cls_name == "whole" and len(records) > WHOLE_CAP:
                random.shuffle(records)
                records = records[:WHOLE_CAP]

            for r in records:
                dst = os.path.join(cls_dir, os.path.basename(r["local_path"]))
                if not os.path.exists(dst):
                    shutil.copy2(r["local_path"], dst)
                r_new = dict(r)
                r_new["balanced_path"] = dst
                r_new["is_aug"] = 0
                balanced_rows.append(r_new)

            cur_count = len(records)
            aug_idx = 0
            while cur_count < TARGET_TRAIN:
                base_r = records[aug_idx % len(records)]
                variant = (aug_idx // len(records)) % 9
                img = cv2.imread(base_r["local_path"])
                if img is not None:
                    aug_img = geom_augment(img, variant)
                    stem, ext = os.path.splitext(os.path.basename(base_r["local_path"]))
                    dst = os.path.join(cls_dir, f"{stem}_gaug{aug_idx}{ext}")
                    cv2.imwrite(dst, aug_img)
                    r_aug = dict(base_r)
                    r_aug["balanced_path"] = dst
                    r_aug["is_aug"] = 1
                    balanced_rows.append(r_aug)
                    cur_count += 1
                aug_idx += 1

            summary[split][cls_name] = cur_count

    out_csv = os.path.join(OUT_ROOT, "balanced_splits.csv")
    pd.DataFrame(balanced_rows).to_csv(out_csv, index=False)
    with open(os.path.join(OUT_ROOT, "balance_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("DATASET V3 BALANCED SUMMARY:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
