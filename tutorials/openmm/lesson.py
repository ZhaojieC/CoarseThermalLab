"""A force-group experiment on fixed configurations. New code under MIT."""
import argparse
import csv
import math
import os
from pathlib import Path
from statistics import fmean, pstdev

os.environ.setdefault("OPENMM_CPU_THREADS", "1")
import openmm as mm
from openmm import unit

REST = 0.20
ANCHOR = 0.30
GRID = tuple(i / 1000 for i in range(100, 401, 25))
ENERGY = unit.kilojoule_per_mole
FORCE = ENERGY / unit.nanometer


def models(bias):
    """Return three stiffnesses and one shared quartic coefficient per scenario."""
    if not math.isfinite(bias) or bias <= -100:
        raise ValueError("Choose a finite bias greater than -100.")
    k = 100.0 + float(bias)
    return {
        "exact": ((100, 100, 100), 0),
        "one": ((100, 100, 130), 0),
        "one_plus_common": ((k, k, k+30), 0),
        "common": ((k, k, k), 0),
        "curved": ((k, k, k), 1000),
    }


def context_for(stiffnesses, quartic):
    system = mm.System()
    for _ in range(2):
        system.addParticle(12 * unit.dalton)
    for index, k in enumerate(stiffnesses):
        term = mm.CustomBondForce("0.5*k*d^2 + 0.25*c*(d^2-0.01)^2; d=r-0.20")
        term.addPerBondParameter("k")
        term.addPerBondParameter("c")
        term.addBond(0, 1, [float(k), float(quartic)])
        term.setForceGroup(index)
        system.addForce(term)
    # A Context needs an integrator. We never call step().
    integrator = mm.VerletIntegrator(0.001 * unit.picosecond)
    platform = mm.Platform.getPlatformByName("Reference")
    return mm.Context(system, integrator, platform)


def read_group(context, r, group):
    context.setPositions([(0, 0, 0), (r, 0, 0)] * unit.nanometer)
    state = context.getState(energy=True, forces=True, groups={group})
    energy = state.getPotentialEnergy().value_in_unit(ENERGY)
    vectors = state.getForces(asNumpy=True).value_in_unit(FORCE)
    return energy, vectors


def metrics(forces, truth):
    """Use three signed components in a common frame, with the same units."""
    if len(forces) != 3 or not all(math.isfinite(v) for v in (*forces, truth)):
        raise ValueError("Supply three finite forces and one finite reference.")
    mean = fmean(forces)
    return mean, pstdev(forces), abs(mean - truth)


def calibrate(r, mean, measured):
    if r == REST:
        raise ValueError("The rest position cannot identify stiffness.")
    return (measured - mean) / (r - REST)


def experiment(bias=30.0, distances=GRID):
    grid = tuple(float(r) for r in distances)
    if ANCHOR not in grid or any(not math.isfinite(r) or r <= 0 for r in grid):
        raise ValueError("Include 0.30 nm and use positive, finite separations.")
    if len(set(grid)) != len(grid):
        raise ValueError("Use unique distances.")
    raw, results = [], []
    for case, (ks, c) in models(bias).items():
        ctx = context_for(ks, c)
        means = []
        for r in grid:
            truth = -100*(r-REST)
            forces = []
            for group, k in enumerate(ks):
                energy, f = read_group(ctx, r, group)
                forces.append(float(f[1, 0]))
                raw.append(dict(case=case, r_nm=r, group=group, k=k, c=c, energy=energy,
                                left_x=f[0,0], left_y=f[0,1], left_z=f[0,2],
                                right_x=f[1,0], right_y=f[1,1], right_z=f[1,2]))
            mean, spread, error = metrics(forces, truth)
            means.append(dict(case=case, r_nm=r, truth=truth, mean=mean,
                              spread=spread, error=error))
        del ctx
        anchor = next(row for row in means if row["r_nm"] == ANCHOR)
        correction = calibrate(ANCHOR, anchor["mean"], -10.0)
        for row in means:
            fixed = row["mean"] + correction*(row["r_nm"]-REST)
            results.append(dict(**row, delta_k=correction, calibrated=fixed,
                                residual=abs(fixed-row["truth"])))
    return raw, results


def plot(rows):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(8.1, 3.15))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=.073, right=.98, top=.82, bottom=.33, wspace=.32)
    styles = {"one": ("#0B6881", "-", "One shifted"),
              "one_plus_common": ("#BD4F26", "--", "One + common"),
              "common": ("#66519B", "-.", "Common only"),
              "curved": ("#177957", "-", "Common + quartic")}
    handles = {}
    for ax, field, title in zip(axes, ["spread","error","residual"],
        ["a   Spread", "b   Error of mean", "c   After calibration"]):
        for case, (color, style, label) in styles.items():
            if field != "residual" and case == "curved":
                continue
            if field == "residual" and case not in ("common","curved"):
                continue
            part = sorted((r for r in rows if r["case"]==case), key=lambda r:r["r_nm"])
            line, = ax.plot([r["r_nm"] for r in part],[r[field] for r in part],
                            style, lw=2, color=color, label=label)
            handles[case]=line
        ax.set_title(title,loc="left",fontsize=10,weight="bold")
        ax.set_xlabel("Separation (nm)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.22)
        if field=="residual":
            ax.axvline(ANCHOR,color="#444444",lw=.9,ls=":")
            ax.scatter([ANCHOR],[0],color="#333333",s=17,zorder=4)
    axes[0].set_ylabel("kJ mol$^{-1}$ nm$^{-1}$",fontsize=9)
    fig.legend(handles=list(handles.values()),ncol=4,frameon=False,loc="lower center",fontsize=8)
    return fig


def run(bias=30.0, output="results", distances=GRID):
    raw, rows = experiment(bias, distances)
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in [("forces.csv", raw), ("summary.csv", rows)]:
        with (folder/name).open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f, fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    fig=plot(rows)
    fig.savefig(folder/"forces.png",dpi=180)
    print("OpenMM Reference | right particle | kJ/mol/nm")
    print("At 0.30 nm             mean    spread     error")
    for row in rows:
        if row["r_nm"] == ANCHOR:
            print(f"{row['case']:19s} {row['mean']:7.3f} {row['spread']:9.3f} {row['error']:9.3f}")
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bias",type=float,default=30.0,help="shared stiffness increment in kJ/mol/nm^2")
    parser.add_argument("--output",default="results")
    options=parser.parse_args()
    run(options.bias,options.output)
