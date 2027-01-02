"""Replay the collected data without overwriting live orders or re-fetching historical metadata."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def execute(root, script, *args):
    paths = [root/"src",root/"scripts",root/"scripts/phase2b"]
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")
    env["PYTHONPATH"] = os.pathsep.join([*map(str,paths),env.get("PYTHONPATH","")])
    subprocess.run([sys.executable,"-u",root/"scripts"/script,*args],cwd=root,env=env,check=True)


def main(full):
    execute(ROOT,"run_phase6.py")
    execute(ROOT,"phase6_ml_gate.py")
    execute(ROOT,"fundamental_pit.py")
    execute(ROOT,"run_variants.py")
    execute(ROOT,"veto_study.py")
    execute(ROOT,"sizing_study.py")
    execute(ROOT,"dynamic_inputs.py")
    execute(ROOT,"run_dynamic.py")
    execute(ROOT,"overlay_forecasts.py")
    execute(ROOT,"run_overlays.py")
    execute(ROOT,"early_study.py")
    execute(ROOT,"four_stress.py")
    execute(ROOT,"four_shuffle.py")
    execute(ROOT,"daily_marks.py")
    execute(ROOT,"edge_frequency.py")
    execute(ROOT,"tearsheets.py")
    execute(ROOT,"sizing_grid.py")
    execute(ROOT,"side_calibration.py")
    execute(ROOT,"common_stress.py")
    execute(ROOT,"size_fill_stress.py")
    execute(ROOT,"read_risk.py")
    execute(ROOT,"exit_study.py")
    execute(ROOT,"read_exits.py")
    execute(ROOT,"final_stops.py")
    execute(ROOT,"stop_caps.py")
    execute(ROOT,"ml_attribution.py")
    execute(ROOT,"paper_rules_chart.py")
    execute(ROOT,"audit_paper_timing.py")
    execute(ROOT,"rt_ml_study.py")
    execute(ROOT,"rt_early_study.py")
    execute(ROOT,"rt_window_study.py")
    for part in ("panel","bias","calibration","accounts","shuffle","report"):
        env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(ROOT/"src"),str(ROOT/"scripts"),
                                                      os.environ.get("PYTHONPATH","")]))
        subprocess.run([sys.executable,"-m","scripts.rt_final_"+part],cwd=ROOT,env=env,check=True)
    if not full:
        execute(ROOT,"publish_research.py","--rt-only")
        execute(ROOT,"check_phase6.py")
        return
    with TemporaryDirectory(prefix="rt_archive_") as tmp:
        work = Path(tmp)
        # Do not run older research code against either paper database.
        for folder in ("scripts","src","data","assets"):
            shutil.copytree(ROOT/folder,work/folder,ignore=shutil.ignore_patterns(
                "__pycache__","paper_ledger*","phase6_forward*","*.pkl","*.duckdb*"))
        for folder in ("00_shared_eda", "01_rotten_tomatoes"):
            (work/"notebooks"/folder).mkdir(parents=True)
        for script in ("phase0_analysis", "build_rich_phase0_notebook",
                       "build_phase0_5_screener", "build_phase0_5b_deep_audit",
                       "run_phase1_2_evaluation", "build_phase1_2_notebook",
                       "phase2b/run_sprint1_ablation", "phase2b/run_sprint2_ablation",
                       "phase2b/run_sprint3_full_zoo", "phase2b/finalize_sprint3",
                       "build_phase2b_notebook",
                       "build_phase3_trading_notebook"):
            execute(work,script+".py")
        # Only the derived research results cross back into the project.
        for pattern in ("phase0*results.json","phase1_2_results.json",
                        "pit_store/oos_*.parquet","pit_store/kelly_trades_taker.parquet",
                        "phase2b/sprint*results.json","phase2b/sprint*.parquet"):
            for path in (work/"data").glob(pattern):
                shutil.copy2(path,ROOT/path.relative_to(work))
        execute(ROOT,"publish_research.py",work)
        execute(ROOT,"check_phase6.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true",help="Also refit the earlier studies in isolation.")
    main(parser.parse_args().full)
