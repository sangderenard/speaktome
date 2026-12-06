"""The scope probe insert: a chain of boards, each a SymPy law row on the canvas.

Owner, 2026-12-04: "a high quality scope probe baseline like you'd get on a
dream scope, protect, allow adjustment, perhaps use our spectral analyzer
filter band kernels". The probe is a chain of boards on a Nodus canvas, one
law row each, FIFOs between them; any stage can be switched out:

    source -> ground lead -> attenuator -> input protection -> front end
           -> bandwidth (coupling, limit) -> band split

Every stage holds its input over each sample interval dt (zero-order hold)
and advances its own state exactly over that interval. Between two stages a
FIFO carries one value per sample, so a stage sees the previous stage's
output held, as a sampled chain does. That is the one declared departure from
a single continuous circuit: stages that are separate rows do not load each
other within an interval (the ground lead drives the probe's input
capacitance, given to it as its own parameter).

Adjustments are parameter columns: changed live through the canvas, never by
rebuilding a law.

The band kernels follow spectral-analyzer/crossover.py: its Linkwitz-Riley
mask 1/(1 + (f/fc)^order) is the magnitude of a Butterworth filter of order
order/2, squared. Here that filter is CAUSAL: the same magnitude, the phase a
real circuit has. The complementary band is input - lowpass, as crossover.py
builds it, so the bands sum to the signal exactly.
"""
from __future__ import annotations

import math

import sympy as sp

try:                                   # beside engine_toy/signal_ports.py
    from signal_ports import InsertBoard
except ImportError:                    # pragma: no cover - scratch use
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class InsertBoard:
        key: str
        label: str
        signal_input: str
        signal_outputs: tuple
        state: dict
        parameters: dict
        equations: object = None
        note: str = ""

        def law(self):
            return tuple(self.equations()) if self.equations is not None else ()


def _r(name):
    return sp.Symbol(name, real=True)


def _eq(name, value):
    return sp.Eq(_r(name), value, evaluate=False)


TINY = sp.Float("1e-300")


# ------------------------------------------------------------ compensated attenuator
def attenuator_equations():
    """The probe's divider: tip R1 || C1 in series, the scope's input R2 || C2 to ground.

    Kirchhoff at the scope node with the probe voltage held over the interval
    is solved by SymPy (dsolve). At the interval's start the held voltage steps;
    the node's charge is conserved across the step (the capacitive divide).
    Compensated when R1 C1 = R2 C2: the step is then flat.
    """
    t = sp.Symbol("t", nonnegative=True)
    R1, C1, R2, C2, dt = (sp.Symbol(n, positive=True) for n in
                          ("tip_resistance", "tip_capacitance", "input_resistance", "input_capacitance", "dt"))
    vin, vprev, vout = _r("probe_voltage"), _r("probe_voltage_previous"), _r("attenuator_voltage")
    v = sp.Function("v")
    ode = sp.Eq((vin - v(t))/R1 + C1*sp.diff(vin - v(t), t), v(t)/R2 + C2*sp.diff(v(t), t))
    q = sp.Symbol("q")
    jump = sp.solve(sp.Eq(C1*((vin - vprev) - q), C2*q), q)[0]
    nxt = sp.dsolve(ode, v(t), ics={v(0): vout + jump}).rhs.subs(t, dt)
    return (
        _eq("attenuator_voltage_next", nxt),
        _eq("probe_voltage_previous_next", vin),
    )


# 10:1 passive probe, textbook values: 9 Mohm tip into the scope's 1 Mohm || 15 pF
# (input plus cable), compensated by a trim near 1.67 pF.
ATTENUATOR_PRESETS = {
    "1x":   {"tip_resistance": 300.0, "tip_capacitance": 1.0e-9},
    "10x":  {"tip_resistance": 9.0e6, "tip_capacitance": 15.0e-12/9.0},
    "100x": {"tip_resistance": 99.0e6, "tip_capacitance": 15.0e-12/99.0},
}

ATTENUATOR = InsertBoard(
    key="probe_attenuator", label="probe attenuator (1x / 10x / 100x, compensation trim)",
    signal_input="probe_voltage", signal_outputs=("attenuator_voltage_next",),
    state={"attenuator_voltage": "attenuator_voltage_next",
           "probe_voltage_previous": "probe_voltage_previous_next"},
    parameters={**ATTENUATOR_PRESETS["10x"], "input_resistance": 1.0e6, "input_capacitance": 15.0e-12,
                "attenuator_voltage": 0.0, "probe_voltage_previous": 0.0},
    equations=attenuator_equations,
    note="the trim is tip_capacitance: R1 C1 = R2 C2 is flat, more overshoots, less rounds",
)


# ------------------------------------------------------------ 2x2 linear stage, exact
def _exact_2x2(A, state, steady, dt):
    """state(dt) for x' = A x + b, b held: steady + exp(A dt) (state - steady).

    exp(A t) for a 2x2 by Cayley-Hamilton: with m = tr A / 2 and d = m^2 - det A,
    exp(A t) = e^{m t} (cosh(sqrt(d) t) I + sinh(sqrt(d) t)/sqrt(d) (A - m I)),
    cos and sin of sqrt(-d) t when d < 0. Three forms, each finite for every
    input (their arguments are guarded), selected by 0/1 indicators (nested
    Piecewise conditions fold into And, which lowers to a scalar branch):
      ringing      d < 0
      near         0 <= d, sqrt(d) dt < 1   (cosh, sinh: no overflow, no cancellation)
      overdamped   sqrt(d) dt >= 1           (two decaying exponentials: no overflow)
    """
    m = (A[0, 0] + A[1, 1])/2
    d = m**2 - A.det()
    M = A - m*sp.eye(2)
    w = sp.sqrt(sp.Max(-d, TINY))
    s = sp.sqrt(sp.Max(d, TINY))
    sn = sp.Min(s*dt, 1)                                 # the near form's argument, capped
    sf = sp.Max(s, 1/dt)                                 # the far form's rate, floored
    ring = sp.exp(m*dt)*(sp.cos(w*dt)*sp.eye(2) + sp.sin(w*dt)/w*M)
    near = sp.exp(m*dt)*(sp.cosh(sn)*sp.eye(2) + sp.sinh(sn)/sp.Max(s, TINY)*M)
    far = (sp.exp((m + sf)*dt)*(sp.eye(2) + M/sf) + sp.exp((m - sf)*dt)*(sp.eye(2) - M/sf))/2
    is_ring = sp.Piecewise((1, d < 0), (0, True))
    is_far = sp.Piecewise((1, s*dt >= 1), (0, True))
    phi = is_ring*ring + (1 - is_ring)*((1 - is_far)*near + is_far*far)
    dev = sp.Matrix(state) - sp.Matrix(steady)
    return sp.Matrix(steady) + phi*dev


# ------------------------------------------------------------ ground lead
def ground_lead_equations():
    """The ground lead's inductance and resistance in the loop that charges the probe's input.

    L di/dt = v_s - R i - v,   C dv/dt = i - v / R_in,   v_s held over dt.
    A short ground spring rings far above any audio rate; a long clip lead rings
    in the hundred-megahertz range on a fast edge.
    """
    L, Rg, Cin, Rin, dt = (sp.Symbol(n, positive=True) for n in
                           ("ground_lead_inductance", "ground_lead_resistance", "probe_input_capacitance",
                            "probe_input_resistance", "dt"))
    vs, i0, v0 = _r("source_voltage"), _r("lead_current"), _r("lead_voltage")
    A = sp.Matrix([[-Rg/L, -1/L], [1/Cin, -1/(Rin*Cin)]])
    steady = (vs/(Rg + Rin), vs*Rin/(Rg + Rin))
    nxt = _exact_2x2(A, (i0, v0), steady, dt)
    return (
        _eq("lead_voltage_next", nxt[1]),
        _eq("lead_current_next", nxt[0]),
    )


GROUND_LEAD_PRESETS = {
    "spring": {"ground_lead_inductance": 5.0e-9, "ground_lead_resistance": 0.02},
    "clip_15cm": {"ground_lead_inductance": 150.0e-9, "ground_lead_resistance": 0.1},
}

GROUND_LEAD = InsertBoard(
    key="probe_ground_lead", label="probe ground lead (spring / 15 cm clip)",
    signal_input="source_voltage", signal_outputs=("lead_voltage_next",),
    state={"lead_current": "lead_current_next", "lead_voltage": "lead_voltage_next"},
    parameters={**GROUND_LEAD_PRESETS["clip_15cm"], "probe_input_capacitance": 15.0e-12/10.0,
                "probe_input_resistance": 10.0e6, "lead_current": 0.0, "lead_voltage": 0.0},
    equations=ground_lead_equations,
    note="probe_input_capacitance is the probe's (C1 C2 / (C1 + C2) for the divider)",
)


# ------------------------------------------------------------ active front end
def front_end_equations():
    """Offset, fine gain and invert into an amplifier with rails; flags when it clips."""
    v, gain, offset, invert, rail = (_r(n) for n in
                                     ("front_end_input", "front_end_gain", "front_end_offset",
                                      "front_end_invert", "front_end_rail"))
    sign = 1 - 2*invert                                  # invert is 0 or 1
    wanted = sign*gain*(v + offset)
    out = sp.Min(sp.Max(wanted, -rail), rail)
    return (
        _eq("front_end_output", out),
        _eq("front_end_overrange", sp.Piecewise((1, sp.Abs(wanted) > rail), (0, True))),
    )


FRONT_END = InsertBoard(
    key="probe_front_end", label="probe front end (offset, gain, invert, rails)",
    signal_input="front_end_input", signal_outputs=("front_end_output", "front_end_overrange"),
    state={},
    parameters={"front_end_gain": 1.0, "front_end_offset": 0.0, "front_end_invert": 0.0, "front_end_rail": 12.0},
    equations=front_end_equations,
)


# ------------------------------------------------------------ causal Linkwitz-Riley
def _butterworth(k, s):
    """Butterworth polynomial of order k (poles on the unit circle, left half plane)."""
    pairs = sp.prod([s**2 - 2*sp.cos(sp.pi*(2*j + k - 1)/(2*k))*s + 1 for j in range(1, k//2 + 1)])
    return pairs*((s + 1) if k % 2 else 1)


def _lr_poles(k):
    """The upper-half-plane poles of the order-k Butterworth (and -1 when k is odd)."""
    poles = [sp.cos(sp.pi*(2*j + k - 1)/(2*k)) + sp.I*sp.sin(sp.pi*(2*j + k - 1)/(2*k))
             for j in range(1, k//2 + 1)]
    return poles + ([sp.Integer(-1)] if k % 2 else [])


def linkwitz_riley_lowpass(order, u, states, x):
    """One step of a causal Linkwitz-Riley lowpass of `order`, exact for u held over the interval.

    H(s) = 1 / B(s)^2 with B the Butterworth polynomial of order/2, s in units
    of the cutoff (x = 2 pi fc dt). Every pole of H is double, so H is a sum of
    r2/(s-p)^2 + r1/(s-p) over its poles. Each pole is one Jordan chain driven
    by u: z2' = p z2 + u, z1' = p z1 + z2, and y = sum(r2 z1 + r1 z2) (twice the
    real part for a complex pole). The chain's exact step is
    steady + exp(J x)(z - steady), exp(J x) = e^{p x} [[1, x], [0, 1]].
    `states` holds order real numbers: per complex pole Re z1, Im z1, Re z2,
    Im z2; per real pole z1, z2. Returns (y after the step, next states).
    """
    if order < 2 or order % 2:
        raise ValueError("order must be a positive even integer")
    k = order//2
    s = sp.Symbol("s")
    H = 1/_butterworth(k, s)**2
    states = list(states)
    y, nxt, at = 0, [], 0
    for p in _lr_poles(k):
        complex_pole = sp.im(p) != 0
        g = sp.cancel(H*(s - p)**2) if not complex_pole else None
        q = sp.expand(sp.cancel((s - p)**2*H)) if complex_pole else g
        r2 = sp.nsimplify(sp.simplify(q.subs(s, p)))
        r1 = sp.nsimplify(sp.simplify(sp.diff(q, s).subs(s, p)))
        if complex_pole:
            z1 = states[at] + sp.I*states[at + 1]
            z2 = states[at + 2] + sp.I*states[at + 3]
            at += 4
        else:
            z1, z2 = states[at], states[at + 1]
            at += 2
        # steady chain for held u: z2 = -u/p, z1 = u/p^2
        s2, s1 = -u/p, u/p**2
        e = sp.exp(p*x)
        z2n = s2 + e*(z2 - s2)
        z1n = s1 + e*((z1 - s1) + x*(z2 - s2))
        out = r2*z1n + r1*z2n
        if complex_pole:
            y += 2*sp.re(sp.expand_complex(out))
            nxt += [sp.re(sp.expand_complex(z1n)), sp.im(sp.expand_complex(z1n)),
                    sp.re(sp.expand_complex(z2n)), sp.im(sp.expand_complex(z2n))]
        else:
            y += out
            nxt += [z1n, z2n]
    return y, nxt


def _lr_symbols(prefix, order):
    return [_r(f"{prefix}_{j}") for j in range(order)]


# ------------------------------------------------------------ bandwidth: coupling and limit
def bandwidth_equations(order=4):
    """AC coupling (input - LR lowpass at the coupling corner) then the bandwidth limit (LR lowpass).

    coupling_ac and bandwidth_limit are switches (0 or 1); a switched-out
    filter keeps running on its input, so switching it in is seamless.
    """
    x_in, dt, f_ac, f_bw, ac, bw = (_r(n) for n in
                                    ("bandwidth_input", "dt", "coupling_corner", "bandwidth_corner",
                                     "coupling_ac", "bandwidth_limit"))
    ac_states, bw_states = _lr_symbols("coupling_state", order), _lr_symbols("bandwidth_state", order)
    low, ac_next = linkwitz_riley_lowpass(order, x_in, ac_states, 2*sp.pi*f_ac*dt)
    coupled = x_in - ac*low
    limited, bw_next = linkwitz_riley_lowpass(order, coupled, bw_states, 2*sp.pi*f_bw*dt)
    out = bw*limited + (1 - bw)*coupled
    return (_eq("bandwidth_output", out),
            *(_eq(f"coupling_state_{j}_next", e) for j, e in enumerate(ac_next)),
            *(_eq(f"bandwidth_state_{j}_next", e) for j, e in enumerate(bw_next)))


def bandwidth_board(order=4):
    states = {f"{p}_{j}": f"{p}_{j}_next" for p in ("coupling_state", "bandwidth_state") for j in range(order)}
    return InsertBoard(
        key=f"probe_bandwidth_lr{order}", label=f"probe bandwidth (AC coupling, limit; causal LR{order})",
        signal_input="bandwidth_input", signal_outputs=("bandwidth_output",),
        state=states,
        parameters={"coupling_corner": 10.0, "bandwidth_corner": 20.0e6, "coupling_ac": 0.0,
                    "bandwidth_limit": 0.0, **{c: 0.0 for c in states}},
        equations=lambda: bandwidth_equations(order),
        note="crossover.py's LR magnitude with causal phase; switched-out filters keep tracking",
    )


# ------------------------------------------------------------ band split
def band_split_equations(crossovers=3, order=4):
    """crossover.py's balanced tree of 2-way splits, causal: lp = LR(x, fc), hp = x - lp.

    The crossover frequencies are parameters band_corner_0 < ... ; the bands
    sum to the input exactly, every sample.
    """
    x_in, dt = _r("band_input"), _r("dt")
    corners = [_r(f"band_corner_{j}") for j in range(crossovers)]
    eqs_states = []

    def split(signal, xo):
        if not xo:
            return [signal]
        mid = len(xo)//2
        j = corners.index(xo[mid])
        low, nxt = linkwitz_riley_lowpass(order, signal, _lr_symbols(f"band_state_{j}", order),
                                          2*sp.pi*xo[mid]*dt)
        eqs_states.extend(_eq(f"band_state_{j}_{i}_next", e) for i, e in enumerate(nxt))
        return split(low, xo[:mid]) + split(signal - low, xo[mid + 1:])

    bands = split(x_in, corners)
    return (*(_eq(f"band_{b}", e) for b, e in enumerate(bands)), *eqs_states)


def band_split_board(crossovers=3, order=4, corners=(200.0, 2000.0, 20000.0)):
    states = {f"band_state_{j}_{i}": f"band_state_{j}_{i}_next" for j in range(crossovers) for i in range(order)}
    return InsertBoard(
        key=f"probe_band_split_{crossovers + 1}_lr{order}",
        label=f"probe band split ({crossovers + 1} bands, causal LR{order})",
        signal_input="band_input", signal_outputs=tuple(f"band_{b}" for b in range(crossovers + 1)),
        state=states,
        parameters={**{f"band_corner_{j}": float(c) for j, c in enumerate(corners)}, **{c: 0.0 for c in states}},
        equations=lambda: band_split_equations(crossovers, order),
        note="bands sum to the input exactly (hp = input - lp, as crossover.py)",
    )
