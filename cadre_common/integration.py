"""RK4 step shared by the state equations."""


def rk4_step(rate, y, h):
    """Combination of the four RK4 stages of rk4.py."""
    n = len(y)
    a = rate(y)
    b = rate([y[i] + h / 2.0 * a[i] for i in range(n)])
    c = rate([y[i] + h / 2.0 * b[i] for i in range(n)])
    d = rate([y[i] + h * c[i] for i in range(n)])
    return [y[i] + h / 6.0 * (a[i] + 2 * (b[i] + c[i]) + d[i]) for i in range(n)]
