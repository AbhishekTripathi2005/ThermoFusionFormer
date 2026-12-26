"""Optional Render build step. Retrieve authorized files and export CPU inference."""
import hashlib
import os
import subprocess
import sys
import urllib.request
from src.model_files import BEST, NOVELTY


def download(url, path, sha256):
    if path.exists():
        with path.open('rb') as existing:
            if hashlib.file_digest(existing, 'sha256').hexdigest() == sha256:
                return
    if not url.startswith('https://'):
        raise ValueError('The checkpoint download must use HTTPS.')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part')
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=120) as response, temp.open('wb') as target:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                target.write(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError(f'Checkpoint integrity verification failed for {path.name}.')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    best_url = os.environ.get('THERMOFUSION_BEST_URL')
    novelty_url = os.environ.get('THERMOFUSION_NOVELTY_URL')
    if not best_url and not novelty_url:
        print('No checkpoint URLs configured. The hosted dashboard will use recorded results.')
        return
    if not best_url or not novelty_url:
        raise ValueError('Both authorized checkpoint URLs must be configured.')
    download(best_url, BEST, 'eb4f7d4ab72e7f7d366686333b2dd8a7cb6ab24845548f6179cc821fec8ed278')
    download(novelty_url, NOVELTY, '04a01895bffa3536c3ae74aba935ea48a5f785f09c9e67ca65a3ab406ba6fd78')
    commands = [
        [sys.executable,'-m','pip','install','torch','torchvision','--index-url','https://download.pytorch.org/whl/cpu'],
        [sys.executable,'-m','pip','install','-r','requirements.txt','onnx','onnxscript'],
        [sys.executable,'setup_osformer.py'],
        [sys.executable,'export_onnx.py'],
    ]
    for command in commands:
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
