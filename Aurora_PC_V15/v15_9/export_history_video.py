"""Export three complete old trials without writing into their source folders."""
from video import ROOT,read,export
source=ROOT/'runs/20261224_164326_103694_9079380a32_V158_LIVE'
for case in ('D04','D08','D09'):
    trial,=[p for p in source.glob(case+'_*') if read(p/'trial.json')['state']=='COMPLETE']
    dest=ROOT/'results/v15_9/workbench/history_video'/trial.name
    if not dest.exists():export(trial,dest)
    manifest=read(dest/'video.json');assert manifest['trial']==trial.name
    print(case,manifest['raw'],manifest['review'],flush=True)
