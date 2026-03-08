# region imports
import numpy as np
from scipy.optimize import fsolve
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
# endregion

# region functions
def ff(Re, rr, CBEQN=False):
    """
    Compute the Darcy friction factor f for a given Reynolds number and relative roughness.

    Step-by-step:
    1. If CBEQN is True, solve the Colebrook equation iteratively using fsolve.
    2. If CBEQN is False, use the laminar flow formula f = 64/Re.

    :param Re: Reynolds number
    :param rr: Relative roughness ε/D
    :param CBEQN: Boolean flag to use Colebrook equation
    :return: Friction factor f
    """
    if CBEQN:
        cb = lambda f: 1.0 / np.sqrt(f) + 2.0 * np.log10(rr / 3.7 + 2.51 / (Re * np.sqrt(f)))
        result = fsolve(cb, 0.02)
        return result[0]
    else:
        return 64.0 / Re


def plotMoody(plotPoint=False, pt=(0, 0)):
    """
    Generate a Moody diagram showing friction factor vs Reynolds number for various relative roughnesses.

    Step-by-step:
    1. Create log-spaced arrays for Re in laminar, transitional, and turbulent ranges.
    2. Define a range of relative roughness values.
    3. Compute friction factors for each regime.
    4. Plot the curves using log-log scale.

    :param plotPoint: Boolean to optionally plot a single point
    :param pt: Tuple (Re, f) for the point to plot
    :return: None
    """
    # Step 1: Reynolds number ranges
    ReValsCB = np.logspace(np.log10(4000), np.log10(1E8), 200)
    ReValsL = np.logspace(np.log10(600.0), np.log10(2000.0), 20)
    ReValsTrans = np.logspace(np.log10(2000), np.log10(4000), 20)

    # Step 2: Relative roughness values
    rrVals = np.array([
        0, 1E-6, 5E-6, 1E-5, 5E-5, 1E-4, 2E-4, 4E-4, 6E-4, 8E-4,
        1E-3, 2E-3, 4E-3, 6E-3, 8E-3, 1.5E-2, 2E-2, 3E-2, 4E-2, 5E-2
    ])

    # Step 3: Friction factors
    ffLam = np.array([ff(Re, 0, False) for Re in ReValsL])
    ffTrans = np.array([ff(Re, 0, False) for Re in ReValsTrans])
    ffCB = np.array([[ff(Re, relRough, True) for Re in ReValsCB] for relRough in rrVals])

    # Step 4: Plotting
    plt.figure(figsize=(12, 8))
    plt.loglog(ReValsL, ffLam, 'b-', label='Laminar')
    plt.loglog(ReValsTrans, ffTrans, 'b--', label='Transitional')

    for nRelR in range(len(rrVals)):
        plt.loglog(ReValsCB, ffCB[nRelR], color='k')
        plt.annotate(f"{rrVals[nRelR]:.3f}", xy=(ReValsCB[-1], ffCB[nRelR][-1]), fontsize=8)

    plt.xlim(600, 1E8)
    plt.ylim(0.008, 0.10)
    plt.xlabel(r"Reynolds number $Re$", fontsize=16)
    plt.ylabel(r"Friction factor $f$", fontsize=16)
    plt.text(2.5E8, 0.02, r"Relative roughness $\frac{\epsilon}{D}$", rotation=90, fontsize=16)

    ax = plt.gca()
    ax.tick_params(axis='both', which='both', direction='in', top=True, right=True, labelsize=12)
    ax.tick_params(axis='both', grid_linewidth=1, grid_linestyle='solid', grid_alpha=0.5)
    ax.tick_params(axis='y', which='minor')
    ax.yaxis.set_minor_formatter(FormatStrFormatter("%.3f"))
    plt.grid(which='both')

    if plotPoint:
        plt.plot(pt[0], pt[1], marker='o', markersize=12,
                 markeredgecolor='red', markerfacecolor='none')

    plt.legend()
    plt.title("Moody Diagram", fontsize=18)
    plt.show()


def main():
    """
    Driver function for generating the Moody diagram.

    Step-by-step:
    1. Call plotMoody() with default settings.
    2. Display the completed Moody diagram to the user.

    :return: None
    """
    plotMoody()
# endregion

# region function calls
if __name__ == "__main__":
    main()
# endregion
