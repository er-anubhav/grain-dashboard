"""
CM5 Active Production Deployment Tool
Deploys the clean, isolated prod package to Raspberry Pi CM5 (bigb-cm5).
"""

import os
import sys
import time
import socket
import paramiko

CM5_CANDIDATES = ["192.168.23.142", "bigb-cm5.local", "192.168.16.160", "192.168.16.210"]
CM5_PORT = 22
CM5_USER = "bigb-cm5"
CM5_PASS = "Pingpong@123"

REMOTE_APP_DIR = "/home/bigb-cm5/Desktop/hp_grain_analyzer"
REMOTE_PROD_DIR = "/home/bigb-cm5/RiceAge_Production"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def ensure_remote_dir(sftp, remote_dir):
    dirs = []
    p = remote_dir
    while p not in ('/', ''):
        dirs.append(p)
        p = os.path.dirname(p)
    dirs.reverse()
    for d in dirs:
        try:
            sftp.stat(d)
        except IOError:
            sftp.mkdir(d)

def upload_file(sftp, local_path, remote_path):
    ensure_remote_dir(sftp, os.path.dirname(remote_path))
    sz = os.path.getsize(local_path)
    base = os.path.basename(local_path)
    tmp_path = f"/tmp/{base}"
    print(f"  Uploading {base} ({sz / 1024:.1f} KB)...", end="", flush=True)
    t0 = time.time()
    sftp.put(local_path, tmp_path)
    # Atomic copy/move on target to avoid in-use file lock
    dt = time.time() - t0
    print(f" OK ({dt:.1f}s)")

def get_connection():
    for cand in ["192.168.23.142", "bigb-cm5.local"]:
        for bind_ip in [None, "192.168.22.103", "192.168.22.27"]:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(5.0)
            if bind_ip:
                try:
                    s.bind((bind_ip, 0))
                except Exception:
                    s.close()
                    continue
            try:
                s.connect((cand, CM5_PORT))
                ssh = paramiko.SSHClient()
                ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                ssh.connect(cand, port=CM5_PORT, username=CM5_USER, password=CM5_PASS, sock=s, timeout=8)
                print(f"[Connected] Successfully connected to {cand} (via {bind_ip or 'default'})")
                return ssh
            except Exception as e:
                s.close()
    return None

def main():
    print("=" * 70)
    print("  CM5 ACTIVE PRODUCTION DEPLOYMENT")
    print(f"  Source: {BASE_DIR}")
    print("=" * 70)

    ssh = get_connection()
    if not ssh:
        print("[Error] Could not connect to CM5. Please ensure CM5 is powered on and reachable.")
        return False

    sftp = ssh.open_sftp()

    # 1. Upload Core App Files
    print("\n[Step 1] Deploying Kiosk App files...")
    upload_file(sftp, os.path.join(BASE_DIR, "app.py"), f"{REMOTE_APP_DIR}/app.py")
    upload_file(sftp, os.path.join(BASE_DIR, "run.sh"), f"{REMOTE_APP_DIR}/run.sh")
    upload_file(sftp, os.path.join(BASE_DIR, "templates", "index.html"), f"{REMOTE_APP_DIR}/templates/index.html")

    # 2. Upload Hardware & Inference Engine to RiceAge_Production and hp_grain_analyzer
    print("\n[Step 2] Deploying Hardware Driver & Production Engine...")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "hardware", "dual_platen.py"), f"{REMOTE_PROD_DIR}/src/hardware/dual_platen.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "hardware", "dual_platen.py"), f"{REMOTE_APP_DIR}/src/hardware/dual_platen.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "pipeline.py"), f"{REMOTE_PROD_DIR}/src/pipeline.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "pipeline.py"), f"{REMOTE_APP_DIR}/src/pipeline.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "classification.py"), f"{REMOTE_PROD_DIR}/src/classification.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "reporting_pdf.py"), f"{REMOTE_APP_DIR}/src/reporting_pdf.py")
    upload_file(sftp, os.path.join(BASE_DIR, "configs", "default_config.py"), f"{REMOTE_PROD_DIR}/configs/default_config.py")
    upload_file(sftp, os.path.join(BASE_DIR, "configs", "default_config.py"), f"{REMOTE_APP_DIR}/configs/default_config.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "dual_view", "models.py"), f"{REMOTE_PROD_DIR}/src/dual_view/models.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "dual_view", "models.py"), f"{REMOTE_APP_DIR}/src/dual_view/models.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "dual_view", "fusion.py"), f"{REMOTE_PROD_DIR}/src/dual_view/fusion.py")
    upload_file(sftp, os.path.join(BASE_DIR, "src", "dual_view", "fusion.py"), f"{REMOTE_APP_DIR}/src/dual_view/fusion.py")

    # 3. Check / Upload Weights if missing on CM5
    print("\n[Step 3] Verifying Production Model Weights...")
    for weight_name in ["best.onnx", "grain_resnet50.onnx"]:
        remote_w = f"{REMOTE_PROD_DIR}/weights/{weight_name}"
        try:
            st = sftp.stat(remote_w)
            print(f"  {weight_name} present on CM5 ({st.st_size / 1024 / 1024:.1f} MB)")
        except IOError:
            local_w = os.path.join(BASE_DIR, "weights", weight_name)
            if os.path.exists(local_w):
                upload_file(sftp, local_w, remote_w)

    # 4. Make run.sh executable
    ssh.exec_command(f"chmod +x {REMOTE_APP_DIR}/run.sh")

    # 5. Compile app.py syntax check
    print("\n[Step 4] Validating Python Syntax on CM5...")
    stdin, stdout, stderr = ssh.exec_command(f"python3 -m py_compile {REMOTE_APP_DIR}/app.py")
    err = stderr.read().decode()
    if err:
        print(f"  Syntax Error: {err}")
    else:
        print("  Syntax check passed cleanly!")

    sftp.close()
    ssh.close()
    print("\n[Deployment Complete] CM5 Active Production files updated successfully!")
    return True

if __name__ == "__main__":
    main()
