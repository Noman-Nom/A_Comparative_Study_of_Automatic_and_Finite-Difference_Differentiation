"""
Re-run all 4 original visualization scripts at 300 DPI,
saving to D:/thesis/figures/ with thesis naming convention.
"""

import sys
import os
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure

THESIS_FIGS = Path("D:/thesis/figures")
THESIS_FIGS.mkdir(parents=True, exist_ok=True)

VIZ_DIR   = Path("D:/pinns-canpinns-research/visualization")
REPORT_DIR = Path("D:/pinns-canpinns-research/report_figures")
REPORT_DIR.mkdir(exist_ok=True)

DPI = 300

# ── force 300 DPI on every savefig call ──────────────────────────────────────
_orig_savefig = matplotlib.figure.Figure.savefig
def _patched_savefig(self, fname, *args, **kwargs):
    kwargs["dpi"] = DPI
    kwargs.setdefault("bbox_inches", "tight")
    _orig_savefig(self, fname, *args, **kwargs)
matplotlib.figure.Figure.savefig = _patched_savefig

# also patch pyplot.savefig
import matplotlib.pyplot as plt
_orig_plt_savefig = plt.savefig
def _patched_plt_savefig(fname, *args, **kwargs):
    kwargs["dpi"] = DPI
    kwargs.setdefault("bbox_inches", "tight")
    _orig_plt_savefig(fname, *args, **kwargs)
plt.savefig = _patched_plt_savefig

# ── helper ────────────────────────────────────────────────────────────────────
def collect(src_name, dest_name):
    src  = REPORT_DIR / src_name
    dest = THESIS_FIGS / dest_name
    if src.exists():
        shutil.copy2(src, dest)
        print(f"  ✓  {dest_name}  ({dest.stat().st_size // 1024} KB)")
    else:
        print(f"  ✗  {src_name}  — not found at {src}")

def run(label, fn):
    try:
        fn()
        print(f"  [ran] {label}")
    except Exception as e:
        print(f"  [ERR] {label}: {e}")

# ── add viz dir to path for imports ──────────────────────────────────────────
sys.path.insert(0, str(VIZ_DIR))

# =============================================================================
print("\n" + "="*60)
print("  1/4  generate_report_figures.py  (cwd = project root)")
print("="*60)

# generate_report_figures.py uses relative paths from the PROJECT ROOT
# (outputs_archive/..., error_analysis_results.json) — set cwd accordingly
PROJECT_ROOT = Path("D:/pinns-canpinns-research")
os.chdir(str(PROJECT_ROOT))

import generate_report_figures as grf
# Override OUT_DIR so PNGs land in report_figures/ inside project root
grf.OUT_DIR = REPORT_DIR
grf.OUT_DIR.mkdir(exist_ok=True)

run("fig1_three_way",           grf.fig1_three_way)
collect("fig1_three_way_comparison.png",  "fig_ch4_results_three_way.png")

run("fig2_reference_solutions", grf.fig2_reference_solutions)
collect("fig2_reference_solutions.png",   "fig_ch3_cn_reference_solutions.png")

run("fig3_l2_error_summary",    grf.fig3_l2_error_summary)
collect("fig3_l2_error_summary.png",      "fig_ch4_l2_error_real.png")

run("fig4_solution_comparison", grf.fig4_solution_comparison)
collect("fig4_solution_comparison.png",   "fig_ch4_solution_panels.png")

# switch cwd back to viz dir for the remaining scripts
os.chdir(str(VIZ_DIR))

# =============================================================================
print("\n" + "="*60)
print("  2/4  canpinn_paper_comparison.py")
print("="*60)

import canpinn_paper_comparison as cpc

run("create_key_difference_figure", cpc.create_key_difference_figure)
collect("comparison_derivatives_method.png", "fig_ch3_derivatives_comparison.png")

run("create_innovation_flow_figure", cpc.create_innovation_flow_figure)
collect("innovation_flow_pyramid.png", "fig_ch2_innovation_pyramid.png")

# =============================================================================
print("\n" + "="*60)
print("  3/4  optimizer_documentation.py")
print("="*60)

import optimizer_documentation as od

run("fig_D_loss_formulation",  od.fig_D_loss_formulation)
collect("figD_loss_formulation.png",  "fig_ch3_loss_real.png")

run("fig_E_training_pipeline", od.fig_E_training_pipeline)
collect("figE_training_pipeline.png", "fig_ch3_training_real.png")

run("fig_F_optimizer_table",   od.fig_F_optimizer_table)
collect("figF_optimizer_table.png",   "fig_ch3_optimizer_table.png")

# =============================================================================
print("\n" + "="*60)
print("  4/4  loss_function_detailed_breakdown.py")
print("="*60)

import loss_function_detailed_breakdown as lfdb

run("create_pde_residual_computational_graph", lfdb.create_pde_residual_computational_graph)
collect("figG_computational_graph.png",    "fig_ch3_computational_graph.png")

run("create_concrete_numerical_examples",  lfdb.create_concrete_numerical_examples)
collect("figH_numerical_loss_examples.png","fig_ch3_numerical_loss.png")

run("create_weight_initialization_details", lfdb.create_weight_initialization_details)
collect("figI_weight_initialization.png",  "fig_ch3_weight_init.png")

# =============================================================================
print("\n" + "="*60)
print(f"  COMPLETE — {THESIS_FIGS}")
print("="*60)
for f in sorted(THESIS_FIGS.glob("*.png")):
    print(f"  {f.name}  ({f.stat().st_size // 1024} KB)")
