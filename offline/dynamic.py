# batch_run.py

import os
import subprocess
import argparse
import pandas as pd
from datetime import datetime
from tqdm import tqdm
from pathlib import Path
import logging 
def setup_logger(log_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    fh.setLevel(logging.INFO)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)


def main():
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    apk_folder = PROJECT_ROOT / "res/apks"
    main_output_folder = PROJECT_ROOT / "res/dynamic"

    policy_name = "bfs_greedy"
    timeout = 100

    if not os.path.isdir(apk_folder):
        logging.error(f"APK not found -> {apk_folder}")
        return

    os.makedirs(main_output_folder, exist_ok=True)
    log_fpath = os.path.join(main_output_folder, 'batch_run.log')
    setup_logger(log_fpath)
    
    results = []
    apk_files = {f for f in os.listdir(apk_folder) if f.endswith('.apk') and not f.startswith('._')}
    total_apks = len(apk_files)

    for i, apk_name in tqdm(enumerate(apk_files)):
        apk_path = os.path.join(apk_folder, apk_name)
        apk_output_path = os.path.join(main_output_folder, apk_name.replace('.apk', ''))

        if os.path.exists(apk_output_path):
            continue

        command = [
            "droidbot",
            "-a", apk_path,
            "-o", apk_output_path,
            "-policy", policy_name
        ]

        try:
            subprocess.run(command, check=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            logging.error(f"超时: {apk_name} 运行超过 {timeout} 秒，强制终止。")
        except subprocess.CalledProcessError as e:
            logging.error(f"错误: DroidBot在测试 {apk_name} 时异常退出。错误码: {e.returncode}")
        except FileNotFoundError:
            logging.error("\n错误: 'droidbot' 命令未找到！")
            return
        except Exception as e:
            logging.error(f"未知错误: {e}")
            

if __name__ == "__main__":
    main()