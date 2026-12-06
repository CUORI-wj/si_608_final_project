"""Hand-calculable fixtures for the state graph (T03) and engine (T06). Synthetic data lives only here."""
import numpy as np, pandas as pd
from scipy.sparse.csgraph import dijkstra
from transit_project.graph import build_tables, Graph, closure_mask

COST = dict(subway_wait_min=5.0, bus_wait_min=5.0, reboarding_penalty_min=5.0)


def fixture(extra_walk=()):
    stops = pd.DataFrame({"stop_id": list("ABCDEF"), "physical_id": list("ABCDEF"), "mode": "subway",
                          "complex_id": list("ABCDEF")})
    patterns = pd.DataFrame([
        dict(pattern_id="p", ordered_stop_ids=list("ABC"), pickup_rules=["0", "0", "1"], dropoff_rules=["1", "0", "0"]),
        dict(pattern_id="q", ordered_stop_ids=list("DE"), pickup_rules=["0", "1"], dropoff_rules=["1", "0"]),
        dict(pattern_id="loop", ordered_stop_ids=list("ABFA"), pickup_rules=["0"] * 4, dropoff_rules=["0"] * 4),
        dict(pattern_id="br2", ordered_stop_ids=list("ABF"), pickup_rules=["0", "0", "1"], dropoff_rules=["1", "0", "0"]),
    ])
    te = pd.DataFrame([("p", 0, 1, "A", "B", 3.0), ("p", 1, 2, "B", "C", 4.0), ("q", 0, 1, "D", "E", 6.0),
                       ("loop", 0, 1, "A", "B", 10.0), ("loop", 1, 2, "B", "F", 10.0), ("loop", 2, 3, "F", "A", 10.0),
                       ("br2", 0, 1, "A", "B", 3.0), ("br2", 1, 2, "B", "F", 2.0)],
                      columns=["pattern_id", "u_position", "v_position", "u_stop_id", "v_stop_id", "in_vehicle_min"])
    te["mode"] = "subway"
    bc = pd.DataFrame([(p, i, 1) for p, n in [("p", 3), ("q", 2), ("loop", 4), ("br2", 3)] for i in range(n)],
                      columns=["pattern_id", "position", "n_departures_window"])
    walk = pd.DataFrame([("C", "D", 2.0, "subway_interchange"), *extra_walk], columns=["u_stop_id", "v_stop_id", "walk_min", "link_type"])
    return stops, patterns, te, bc, walk


def dist(g, a, b, mask=None):
    return dijkstra(g.csr(mask), indices=g.idx([a]))[0, g.idx([b])[0]]


def graph(**kw):
    s, p, te, bc, w = fixture(**kw)
    return Graph(build_tables(s, p, te, bc, w, "subway", COST)), s


def test_one_ride_one_wait_no_penalty():
    g, _ = graph()
    assert dist(g, "W0|A", "W1|C") == 5 + 3 + 4          # one wait, ride A->B->C, no penalty


def test_two_rides_two_waits_one_penalty_with_walk():
    g, _ = graph()
    assert dist(g, "W0|A", "W1|E") == 5 + 3 + 4 + 2 + (5 + 5) + 6


def test_no_reset_from_W1_to_W0():
    g, _ = graph()
    assert not ((g.E.u.str.startswith("W1|")) & (g.E.v.str.startswith("W0|"))).any()
    assert not ((g.E.u.str.startswith(("O|", "B|"))) & (g.E.v.str.startswith("W0|"))).any()


def test_direction_and_prohibited_boarding():
    g, _ = graph()
    assert np.isinf(dist(g, "W0|C", "W1|A"))             # no reverse travel; C has pickup prohibited on p
    assert not ((g.E.etype == "board0") & (g.E.v == "B|p|2")).any()      # pickup prohibited at C
    assert not ((g.E.etype == "alight") & (g.E.u == "O|p|0")).any()     # cannot alight before riding


def test_loop_and_branch_no_free_shortcut():
    g, _ = graph()
    # loop: A at positions 0 and 3 are distinct states; reaching A again from B costs the remaining loop rides
    assert dist(g, "W0|B", "W1|A") == 5 + 10 + 10
    # branch br2 shares A,B with p: going to F uses br2 (one wait), not a merged state that skips stops
    assert dist(g, "W0|A", "W1|F") == 5 + 3 + 2


def test_reboarding_same_pattern_counts_as_new_boarding():
    g, _ = graph()
    # stay on board A->C on p is 12; alighting at B and reboarding p costs extra wait + penalty
    assert dist(g, "W0|A", "W1|C") == 12
    assert dist(g, "W1|B", "W1|C") == 5 + 5 + 4


def test_closure_removes_onboard_states_without_bridging():
    g, s = graph()
    m, info = closure_mask(g, s, "B")
    assert np.isinf(dist(g, "W0|A", "W1|C", m))           # no train bridged across closed B
    assert dist(g, "W0|A", "W1|C", m) >= dist(g, "W0|A", "W1|C")
    assert info["disabled_onboard_nodes"] == 6            # B and O states at position 1 of p, loop, br2


def test_combined_preserves_subway_costs():
    s, p, te, bc, w = fixture()
    sub = build_tables(s, p, te, bc, w, "subway", COST)
    comb = build_tables(s, p, te, bc, w, "combined", COST)
    m = sub.merge(comb, on=["u", "v"], suffixes=("_s", "_c"))
    assert len(m) == len(sub) and (m.w_s == m.w_c).all()


if __name__ == "__main__":
    import sys
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                f(); print("PASS", k)
            except AssertionError as e:
                fails += 1; print("FAIL", k, e)
    sys.exit(fails)


def test_board_then_alight_without_ride_is_impossible():
    g, _ = graph()
    # returning to B needs real rides: loop B->F->A (5+10+10), re-board at A (5+5) and ride A->B on p (3) = 38.
    # (With a single onboard state per position this would have been 5: board and alight at B without riding.)
    assert dist(g, "W0|B", "W1|B") == 38
    assert not ((g.E.u.str.startswith("B|")) & (g.E.v.str.startswith("W1|"))).any()
