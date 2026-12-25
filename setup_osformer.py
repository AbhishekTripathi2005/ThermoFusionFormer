from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
FORK=ROOT/'vendor'/'OSFormer'
COMMIT='652d2db83a28d6cd0e2308ba15e121f11000c4da'
if not (FORK/'ultralytics').exists():
    subprocess.run(['git','clone','https://github.com/q2479036243/OSFormer.git',str(FORK)],check=True)
    subprocess.run(['git','-C',str(FORK),'checkout',COMMIT],check=True)
# Old fork eagerly computed its platform configuration path despite YOLO_CONFIG_DIR.
path=FORK/'ultralytics/yolo/utils/__init__.py'
source=path.read_text(encoding='utf-8')
source=source.replace("Path(os.getenv('YOLO_CONFIG_DIR', get_user_config_dir()))", "Path(os.environ['YOLO_CONFIG_DIR']) if os.getenv('YOLO_CONFIG_DIR') else get_user_config_dir()")
path.write_text(source,encoding='utf-8')
print('OSFormer runtime prepared.')
