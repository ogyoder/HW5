# region imports
import hw5a as pta
import random as rnd
from matplotlib import pyplot as plt
# endregion


# region constants
# Water properties (English units)
RHO = 1.94          # slugs/ft^3
MU = 2.088e-5       # slug/(ft·s)
# endregion


# region functions
def ffPoint(Re, rr):
    """
    Returns a friction factor based on flow regime:
    - Turbulent (Re >= 4000): Colebrook equation
    - Laminar (Re <= 2000): f = 64/Re
    - Transition: random value from a normal distribution whose mean is
      halfway between laminar and Colebrook predictions and whose standard
      deviation is 20% of that mean.
    """
    if Re >= 4000:
        return pta.ff(Re, rr, CBEQN=True)

    if Re <= 2000:
        return pta.ff(Re, rr)

    # Transition region
    CBff = pta.ff(Re, rr, CBEQN=True)
    Lamff = pta.ff(Re, rr)
    mean = (CBff + Lamff) / 2
    sig = 0.2 * mean
    return rnd.normalvariate(mean, sig)


def computeRe(d_in, eps_micro, Q_gpm):
    """
    Computes velocity, Reynolds number, and relative roughness from:
    - diameter (inches)
    - roughness (micro-inches)
    - flow rate (gpm)
    Uses water properties defined in this file (RHO, MU).
    """
    d_ft = d_in / 12
    eps_ft = eps_micro * 1e-6 / 12
    Q_ft3s = Q_gpm / 448.831  # gpm → ft³/s

    A = 3.14159 * (d_ft**2) / 4
    V = Q_ft3s / A

    # Reynolds number using constants (since hw5a has no rho/mu/nu)
    Re = RHO * V * d_ft / MU

    rr = eps_ft / d_ft
    return Re, rr, V


def headLossPerFoot(f, V, d_in):
    """
    Computes head loss per foot using Darcy–Weisbach:
    hf/L = f * V^2 / (2 g D)
    """
    d_ft = d_in / 12
    g = 32.174  # ft/s²
    return f * V**2 / (2 * g * d_ft)


def plotPoint(Re, f):
    """
    Adds a point to the Moody diagram using the instructor's plotting tool.
    """
    pta.plotMoody(plotPoint=True, pt=(Re, f))
# endregion


# region main
def main():
    """
    Main loop:
    - Prompts user for diameter, roughness, and flow rate
    - Computes Re, rr, friction factor, and head loss per foot
    - Plots the point on the Moody diagram
    - Allows repeated input until user quits
    """
    print("Beyond BYOMD: Enter pipe parameters. Type 'q' to quit.\n")

    while True:
        d_in = input("Pipe diameter (inches): ")
        if d_in.lower() == "q":
            break

        eps_micro = input("Pipe roughness (micro-inches): ")
        if eps_micro.lower() == "q":
            break

        Q_gpm = input("Flow rate (gallons/min): ")
        if Q_gpm.lower() == "q":
            break

        d_in = float(d_in)
        eps_micro = float(eps_micro)
        Q_gpm = float(Q_gpm)

        Re, rr, V = computeRe(d_in, eps_micro, Q_gpm)
        f = ffPoint(Re, rr)
        hfL = headLossPerFoot(f, V, d_in)

        print(f"\nReynolds number: {Re:.2f}")
        print(f"Relative roughness: {rr:.6f}")
        print(f"Friction factor: {f:.6f}")
        print(f"Head loss per foot: {hfL:.6f} ft/ft\n")

        plotPoint(Re, f)
# endregion


# region function calls
if __name__ == "__main__":
    main()
# endregion
