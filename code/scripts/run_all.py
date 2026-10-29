"""Run all experiments serially; publish one canonical output set after success."""
import argparse,os,shutil,subprocess,sys,tempfile,csv
from pathlib import Path


def results_csv_path(base,quick):
    return str((Path(base)/'..'/'results'/('results_quick.csv' if quick else 'results.csv')).resolve())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--resume-stage',type=Path,help='Resume a saved staging directory after interruption')
    parser.add_argument('--render-only',type=Path,help='Regenerate artifacts from an existing measured CSV')
    args=parser.parse_args()
    base=Path(__file__).resolve().parents[1];root=base.parent
    stage=(args.resume_stage if args.resume_stage else Path(tempfile.mkdtemp(prefix='ire-a3-run-'))).resolve()
    suffix='_quick' if args.quick else ''
    csv_stage=stage/'results'/('results_quick.csv' if args.quick else 'results.csv')
    csv_stage.parent.mkdir(exist_ok=True)
    env=os.environ.copy()
    env.update(ANN_RESULTS_CSV=str(csv_stage),PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',ANN_BUILD_THREADS='4')
    flags=['--quick'] if args.quick else []
    def run(cmd,cwd=base,child_env=env):
        print('RUN:',' '.join(map(str,cmd)),flush=True)
        subprocess.run(list(map(str,cmd)),cwd=cwd,env=child_env,check=True)
    print('Staged measurements and recovery directory:',stage,flush=True)
    if args.render_only:
        shutil.copy2(args.render_only.resolve(),csv_stage)
    else:
        for number,name,expected in [(1,'part1_exact.py',4),(2,'run_part2.py',82 if args.quick else 86),(3,'part3_scaling.py',60),(4,'part4_hardgeom.py',20)]:
            existing=[]
            if csv_stage.exists():
                with csv_stage.open(newline='') as f: existing=list(csv.DictReader(f))
            label=f'part{number}';count=sum(r['experiment']==label for r in existing)
            if count==expected:
                print('Reusing completed experiment:',label,flush=True)
                continue
            if count and number!=1:
                # An incomplete phase is remeasured; keep completed earlier phases.
                with csv_stage.open('w',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(existing[0]));writer.writeheader()
                    writer.writerows(r for r in existing if int(r['experiment'][4:])<number)
            extra=['--resume'] if number==1 and count else []
            run([sys.executable,'scripts/'+name,*flags,*extra])
    run([sys.executable,'scripts/validate_results.py',csv_stage,*flags])
    figures=stage/'results'/('figures'+suffix)
    tables=stage/'results'/('tables'+suffix)
    run([sys.executable,'scripts/make_figures.py','--csv',csv_stage,'--output-dir',figures])
    run([sys.executable,'scripts/make_tables.py','--csv',csv_stage,'--output-dir',tables])
    # The CSV is copied without rounding so shared baseline values remain identical.
    target_csv=Path(results_csv_path(base,args.quick));target_csv.parent.mkdir(exist_ok=True)
    shutil.copy2(csv_stage,target_csv)
    for source,target in [(figures,root/'results'/('figures'+suffix)),
                          (tables,root/'results'/('tables'+suffix))]:
        shutil.copytree(source,target,dirs_exist_ok=True)
    print('COMPLETE:',target_csv,flush=True)
    print('Figures:',root/'results'/('figures'+suffix),flush=True)
    print('Tables:',root/'results'/('tables'+suffix),flush=True)

if __name__=='__main__': main()
