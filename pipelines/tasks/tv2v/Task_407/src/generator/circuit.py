"""Series/parallel state authority and independent search of the drawn netlist."""

from collections import deque
import itertools
import random

from . import config


def solve_tree(tree, closed):
    """Return conducting state and bulbs on complete terminal-to-terminal paths."""
    kind = tree[0]
    if kind == "bulb":
        return True, {tree[1]}
    if kind == "switch":
        return tree[1] in closed, set()
    children = [solve_tree(child, closed) for child in tree[1:]]
    conducting = all(x[0] for x in children) if kind == "series" else any(x[0] for x in children)
    lit = set().union(*(x[1] for x in children if x[0])) if conducting else set()
    return conducting, lit


def leaves(tree):
    if tree[0] in ("bulb", "switch"):
        return [tree]
    return [leaf for child in tree[1:] for leaf in leaves(child)]


def build_bulbs(ids, rng, layer, depth=0):
    if len(ids) == 1:
        return ["bulb", ids[0]]
    if layer == 0:
        return [rng.choice(["series", "parallel"]), *[["bulb", i] for i in ids]]
    if depth >= layer:
        return [rng.choice(["series", "parallel"]), *[["bulb", i] for i in ids]]
    cut = rng.randrange(1, len(ids))
    kind = rng.choice(["series", "parallel"])
    return [kind, build_bulbs(ids[:cut], rng, layer, depth + 1),
            build_bulbs(ids[cut:], rng, layer, depth + 1)]


def insert_switch(tree, bulb, switch, before):
    if tree[0] == "bulb" and tree[1] == bulb:
        pair = [["switch", switch], tree] if before else [tree, ["switch", switch]]
        return ["series", *pair]
    if tree[0] in ("bulb", "switch"):
        return tree
    return [tree[0], *[insert_switch(c, bulb, switch, before) for c in tree[1:]]]


def box(tree):
    if tree[0] in ("bulb", "switch"):
        return tree[2], tree[3]
    boxes = [box(c) for c in tree[1:]]
    if tree[0] == "series":
        return sum(w for w, h in boxes) + 8 * (len(boxes) - 1), max(h for w, h in boxes)
    return max(w for w, h in boxes) + 40, sum(h for w, h in boxes) + 16 * (len(boxes) - 1)


def layout(tree):
    """Orthogonal, non-crossing construction with explicitly split junction wires."""
    wires, components = [], []

    def wire(a, b):
        if a != b:
            if a[0] != b[0] and a[1] != b[1]:
                raise ValueError("non-orthogonal wire")
            wires.append((a, b))

    def visit(t, x, y):
        width, height = box(t)
        left, right = (x, y + height / 2), (x + width, y + height / 2)
        if t[0] in ("bulb", "switch"):
            # Fixed symbol span prevents a long open blade from leaving its cell.
            a, b = (x + width / 2 - 16, left[1]), (x + width / 2 + 16, left[1])
            wire(left, a)
            wire(b, right)
            components.append({"id": t[1], "kind": t[0], "a": a, "b": b})
        elif t[0] == "series":
            cursor, previous = x, left
            for child in t[1:]:
                w, h = box(child)
                a, b = visit(child, cursor, y + (height - h) / 2)
                wire(previous, a)
                previous, cursor = b, cursor + w + 8
            wire(previous, right)
        else:
            cursor = y
            terminals = []
            for child in t[1:]:
                w, h = box(child)
                a, b = visit(child, x + (width - w) / 2, cursor)
                wire((x, a[1]), a)
                wire(b, (x + width, b[1]))
                terminals.append(a[1])
                cursor += h + 16
            wire((x, min(terminals)), (x, max(terminals)))
            wire((x + width, min(terminals)), (x + width, max(terminals)))
        return left, right

    left, right = visit(tree, 0, 0)
    width, height = box(tree)
    positive, negative = (-40, left[1]), (-40, height + 35)
    wire(positive, left)
    wire(right, (width + 30, right[1]))
    wire((width + 30, right[1]), (width + 30, negative[1]))
    wire((width + 30, negative[1]), negative)
    points = {p for a, b in wires for p in (a, b)} | {p for c in components for p in (c["a"], c["b"])}
    # No invisible crossing is accepted: intersections must be existing terminals.
    for (a, b), (c, d) in itertools.combinations(wires, 2):
        if (a[0] == b[0]) == (c[0] == d[0]):
            continue
        v1, v2, h1, h2 = (a, b, c, d) if a[0] == b[0] else (c, d, a, b)
        intersection = (v1[0], h1[1])
        if min(h1[0], h2[0]) <= v1[0] <= max(h1[0], h2[0]) and min(v1[1], v2[1]) <= h1[1] <= max(v1[1], v2[1]):
            if intersection not in points:
                raise ValueError("unmarked wire crossing")
    ordered = sorted(points)
    node_id = {p: f"n{i}" for i, p in enumerate(ordered)}
    segments = set()
    for a, b in wires:
        on = sorted(p for p in points if min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
                    and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
                    and ((a[0] == b[0] == p[0]) or (a[1] == b[1] == p[1])))
        segments.update(zip(on, on[1:]))
    edges = [{"id": f"w{i}", "kind": "wire", "u": node_id[a], "v": node_id[b]}
             for i, (a, b) in enumerate(sorted(segments))]
    for component in components:
        edges.append({"id": component["id"], "kind": component["kind"],
                      "u": node_id[component["a"]], "v": node_id[component["b"]]})
    return {"nodes": {node_id[p]: list(p) for p in ordered}, "edges": edges,
            "positive": node_id[positive], "negative": node_id[negative],
            "bounds": [-40, 0, width + 30, height + 35]}


def graph_truth(netlist, closed):
    """Independent oracle: union of bulbs on simple positive-to-negative paths."""
    adj = {n: [] for n in netlist["nodes"]}
    for edge in netlist["edges"]:
        if edge["kind"] == "switch" and edge["id"] not in closed:
            continue
        for a, b in [(edge["u"], edge["v"]), (edge["v"], edge["u"])]:
            adj[a].append((b, edge))
    lit, paths, short = set(), 0, False

    def visit(node, seen, bulbs):
        nonlocal paths, short
        if node == netlist["negative"]:
            paths += 1
            short |= not bulbs
            lit.update(bulbs)
            return
        for target, edge in adj[node]:
            if target not in seen:
                visit(target, seen | {target}, bulbs | ({edge["id"]} if edge["kind"] == "bulb" else set()))

    visit(netlist["positive"], {netlist["positive"]}, set())
    # 0-1 BFS: wires cost zero; bulb and closed-switch components cost one.
    distance = {netlist["positive"]: 0}
    queue = deque([netlist["positive"]])
    while queue:
        node = queue.popleft()
        if node == netlist["negative"]:
            continue
        for target, edge in adj[node]:
            cost = int(edge["kind"] != "wire")
            value = distance[node] + cost
            if value < distance.get(target, 10**9):
                distance[target] = value
                (queue.append if cost else queue.appendleft)(target)
    bulb_distance = {e["id"]: min(distance.get(e["u"], 10**9), distance.get(e["v"], 10**9)) + 1
                     for e in netlist["edges"] if e["kind"] == "bulb" and e["id"] in lit}
    return lit, bulb_distance, paths, short


def construct(index):
    config.sample_id(index)
    seed, layer = 407000000 + index, index // 2500
    rng = random.Random(seed)
    bulbs = rng.randint(*[(2, 3), (4, 5), (6, 7), (8, 8)][layer])
    switches = rng.randint(*[(2, 2), (3, 4), (4, 5), (5, 6)][layer])
    tree = build_bulbs([f"B{i + 1}" for i in range(bulbs)], rng, layer)
    targets = [rng.randrange(bulbs) + 1 for _ in range(switches)]
    # At least two switches in the same branch makes a strict negative possible.
    targets[1] = targets[0]
    for i, bulb in enumerate(targets):
        tree = insert_switch(tree, f"B{bulb}", f"S{i + 1}", bool(rng.getrandbits(1)))
    for leaf in leaves(tree):
        leaf.extend([rng.randint(56, 88), rng.randint(64, 80)])
    switch_ids = [f"S{i + 1}" for i in range(switches)]
    negative = index % 5 == 0
    options = []
    for mask in range(1 << switches):
        closed = {sid for i, sid in enumerate(switch_ids) if mask & (1 << i)}
        before = solve_tree(tree, closed)[1]
        for action in switch_ids:
            if action in closed:
                continue
            after = solve_tree(tree, closed | {action})[1]
            if (not (after - before)) == negative:
                options.append((closed, action, before, after))
    if not options:
        raise ValueError("no state satisfying frozen candidate class")
    closed, action, before, after = rng.choice(options)
    netlist = layout(tree)
    computed_before, _, _, short_before = graph_truth(netlist, closed)
    computed_after, distances, paths, short_after = graph_truth(netlist, closed | {action})
    if before != computed_before or after != computed_after or short_before or short_after:
        raise ValueError("structural/graph disagreement or battery short")
    order = sorted(after - before, key=lambda bulb: (distances[bulb], int(bulb[1:])))
    return {"seed": seed, "candidate_id": f"candidate-{index:09d}", "difficulty": ["easy", "medium", "hard", "expert"][layer],
            "negative": negative, "bulb_count": bulbs, "switch_count": switches,
            "tree": tree, "netlist": netlist, "initial_closed_switches": sorted(closed),
            "action_switch": action, "initial_lit_bulbs": sorted(before),
            "final_lit_bulbs": sorted(after), "newly_lit_bulbs": sorted(after - before),
            "activation_order": order, "bulb_topological_distances": distances,
            "diagram_shift": [rng.randint(-12, 12), rng.randint(-9, 9)],
            "complete_paths_after": paths,
            "activation_frames": {bulb: config.CLOSE_END + i * config.LIGHT_INTERVAL for i, bulb in enumerate(order)}}
