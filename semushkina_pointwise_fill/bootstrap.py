"""Stage separately supplied archives and exact team snapshot; no inference."""
import argparse,shutil,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--archives-dir',type=Path,required=True);a=p.parse_args()
work=ROOT/'work';work.mkdir(exist_ok=True)
for name in ['FAR_Trans_AVITO_Final.zip','FAR-Trans.zip','aiia_fill_july_500.zip']:
 with zipfile.ZipFile(a.archives_dir/name) as z:
  for item in z.infolist():
   path=Path(item.filename)
   if not path.is_absolute() and '..' not in path.parts and '__MACOSX' not in path.parts:z.extract(item,work)
repo=work/'repo'
if not repo.exists():subprocess.run(['git','clone','https://github.com/dimayakovlev014-del/aiia-far-trans.git',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'fetch','origin','b51b442800279a930f6ade0e985cc892738fe503'],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach','b51b442800279a930f6ade0e985cc892738fe503'],check=True)
package=repo/'final_avito/package';package.mkdir(parents=True,exist_ok=True)
shutil.copytree(work/'FAR_Trans_AVITO_Final',package/'FAR_Trans_AVITO_Final',dirs_exist_ok=True)
(ROOT/'checkpoints').mkdir(exist_ok=True);(ROOT/'outputs').mkdir(exist_ok=True)
print('Pinned team snapshot and archives ready; raw data stays ignored by Git.')
