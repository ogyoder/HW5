# region imports
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
# endregion


# region functions
def ode_system(t, X, *params):
    """
    Defines the system of ordinary differential equations describing
    the hydraulic valve dynamics.

    State variables:
    X[0] = x     : piston position
    X[1] = xdot  : piston velocity
    X[2] = p1    : pressure on right side of piston
    X[3] = p2    : pressure on left side of piston

    The governing equations are:

        (p1 - p2)A = m * x_ddot

        y*K_valve*(ps - p1) = ρ*A*x_dot + (V*ρ/β)*p1_dot

        y*K_valve*(p2 - pa) = ρ*A*x_dot - (V*ρ/β)*p2_dot

    Parameters
    ----------
    t : float
        Current time.
    X : list or ndarray
        Current values of the state variables [x, xdot, p1, p2].
    params : tuple
        Physical constants for the system:
        (A, Cd, ps, pa, V, beta, rho, Kvalve, m, y)

    Returns
    -------
    list
        Time derivatives of the state variables:
        [xdot, xddot, p1dot, p2dot]
    """

    # unpack parameters
    A, Cd, ps, pa, V, beta, rho, Kvalve, m, y = params

    # state variables
    x = X[0]
    xdot = X[1]
    p1 = X[2]
    p2 = X[3]

    # piston acceleration
    xddot = (p1 - p2) * A / m

    # pressure derivatives derived from flow equations
    p1dot = (beta / (V * rho)) * (y * Kvalve * (ps - p1) - rho * A * xdot)

    p2dot = (beta / (V * rho)) * (rho * A * xdot - y * Kvalve * (p2 - pa))

    # return derivatives
    return [xdot, xddot, p1dot, p2dot]


def main():
    """
    Solves the hydraulic valve system using solve_ivp and plots the results.

    Steps performed:
    1. Define the time span for simulation.
    2. Define system parameters.
    3. Define initial conditions.
    4. Solve the ODE system using scipy.integrate.solve_ivp.
    5. Extract solution variables.
    6. Plot piston motion and pressures versus time.
    """

    # time vector
    t = np.linspace(0, 0.02, 200)

    # parameters
    myargs = (4.909E-4, 0.6, 1.4E7, 1.0E5, 1.473E-4, 2.0E9, 850.0, 2.0E-5, 30, 0.002)

    # atmospheric pressure
    pa = myargs[3]

    # initial conditions [x, xdot, p1, p2]
    ic = [0, 0, pa, pa]

    # solve the ODE system
    sln = solve_ivp(
        ode_system,
        (t[0], t[-1]),
        ic,
        t_eval=t,
        args=myargs
    )

    # unpack results
    xvals = sln.y[0]
    xdot = sln.y[1]
    p1 = sln.y[2]
    p2 = sln.y[3]

    # plotting

    # First subplot: xdot only
    plt.subplot(2, 1, 1)
    plt.plot(t, xdot, 'b-', label='$\\dot{x}$')
    plt.ylabel('$\\dot{x}$')
    plt.legend(loc='upper right')

    # Second subplot: pressures
    plt.subplot(2, 1, 2)
    plt.plot(t, p1, 'b-', label='$P_1$')
    plt.plot(t, p2, 'r-', label='$P_2$')

    plt.legend(loc='lower right')
    plt.xlabel('Time (s)')
    plt.ylabel('$P_1, P_2$ (Pa)')

    plt.show()


# endregion


# region function calls
if __name__ == "__main__":
    main()
# endregion