"""The two counting targets, recomputed from the decoded graphs.

The released archives carry the counts as labels; prepare.py recomputes them
and requires exact agreement, which also checks the decoding in dgl_bin.py.

star      number of 3-stars K_{1,3}: sum over vertices v of C(deg(v), 3).
triangle  number of triangles (3-cliques).
"""


def star(neighbours):
    return sum(len(nodes) * (len(nodes) - 1) * (len(nodes) - 2) // 6 for nodes in neighbours)


def triangle(neighbours):
    total = 0
    for first in range(len(neighbours)):
        for second in neighbours[first]:
            if second > first:
                total += sum(1 for third in neighbours[first] & neighbours[second] if third > second)
    return total


COUNTERS = {"star": star, "triangle": triangle}
