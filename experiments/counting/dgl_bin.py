"""Read the DGL 0.4.3 graph archive released with Chen et al. (2020).

The published ``dataset1.bin`` / ``dataset2.bin`` are written by DGL's
``save_graphs`` and are normally read back with ``dgl.data.utils.load_graphs``,
which needs DGL and PyTorch.  This module decodes the container directly.
Every read checks the layout below; a byte it does not explain is an error.

Container layout
----------------

All integers are little-endian.  ``dmlc::Stream`` writes a vector as its
``uint64`` length followed by the elements, and a string as its ``uint64``
length followed by the bytes::

    0       uint64      archive magic, 0xDD2E4FF046B4A13F
    8       uint64      version, 1
    16      uint64      graph type tag, 1
    ...                 zero padding
    4096    uint64      number of graphs
            uint64[]    absolute byte offset of each graph record
            uint64[]    node count of each graph
            uint64[]    *directed* edge count of each graph
            uint64      number of label columns
            repeated    label name (string), label values (NDArray)
    offset  graph record, one per graph:
            NDArray     CSR indptr,   int64[node_count + 1]
            NDArray     CSR indices,  int64[directed_edge_count]
            NDArray     CSR edge ids, int64[directed_edge_count]
            uint64[]    node feature tensors (empty in these datasets)
            uint64[]    edge feature tensors (empty in these datasets)

An ``NDArray`` is TVM's ``SaveDLTensor`` record::

    uint64  NDArray magic, 0xDD5E40F096B4A13F
    uint64  reserved
    int32   device type, int32 device id
    int32   number of dimensions
    uint8   dtype code, uint8 dtype bits, uint16 lanes
    int64[] shape
    int64   payload size in bytes
    bytes   payload

Undirectedness
--------------

DGL stores a directed graph, and an undirected input appears as both arcs of
every edge.  :func:`load` requires that: the CSR must be symmetric, loop-free
and free of parallel arcs, so each arc pair becomes one edge of a simple
undirected graph.
"""

import struct

#: Magic of the whole archive, as written by DGL 0.4.3 ``save_graphs``.
ARCHIVE_MAGIC = 0xDD2E4FF046B4A13F

#: Magic of one serialized TVM ``DLTensor``.
NDARRAY_MAGIC = 0xDD5E40F096B4A13F

#: Archive version and graph type tag this reader has been validated against.
SUPPORTED_VERSION = 1
SUPPORTED_GRAPH_TYPE = 1

#: The header is padded out to this offset before the graph directory.
DIRECTORY_OFFSET = 4096

#: ``struct`` format for each ``(dtype code, dtype bits)`` pair seen in these
#: archives: int64 for the CSR arrays, float32 for the label columns.
DTYPE_FORMATS = {(0, 64): "q", (2, 32): "f"}


class ArchiveError(ValueError):
    """The file is not the archive layout documented in this module."""


class _Cursor:
    """A position in the buffer that refuses to read past the end."""

    def __init__(self, data, position=0):
        self.data = data
        self.position = position

    def seek(self, position):
        if not 0 <= position <= len(self.data):
            raise ArchiveError(f"offset {position} is outside the archive")
        self.position = position

    def take(self, count):
        end = self.position + count
        if count < 0 or end > len(self.data):
            raise ArchiveError(
                f"archive ends after {len(self.data)} bytes; "
                f"{count} more were needed at {self.position}")
        chunk = self.data[self.position:end]
        self.position = end
        return chunk

    def unpack(self, format_string):
        size = struct.calcsize(format_string)
        return struct.unpack("<" + format_string, self.take(size))

    def uint64(self):
        return self.unpack("Q")[0]

    def uint64_vector(self):
        count = self.uint64()
        return list(self.unpack(f"{count}Q"))

    def string(self):
        return self.take(self.uint64()).decode("utf-8")


def _ndarray(cursor):
    """Read one serialized ``DLTensor`` and return ``(shape, values)``."""
    magic = cursor.uint64()
    if magic != NDARRAY_MAGIC:
        raise ArchiveError(f"expected an NDArray magic, found {magic:#018x}")
    cursor.uint64()                       # reserved
    cursor.unpack("ii")                   # device type and id
    dimensions = cursor.unpack("i")[0]
    if dimensions < 0:
        raise ArchiveError(f"NDArray has {dimensions} dimensions")
    code, bits, lanes = cursor.unpack("BBH")
    if lanes != 1:
        raise ArchiveError(f"NDArray has {lanes} lanes; only scalars are supported")
    if (code, bits) not in DTYPE_FORMATS:
        raise ArchiveError(f"unsupported NDArray dtype code {code} with {bits} bits")
    shape = list(cursor.unpack(f"{dimensions}q")) if dimensions else []
    elements = 1
    for extent in shape:
        if extent < 0:
            raise ArchiveError(f"NDArray shape {shape} has a negative extent")
        elements *= extent
    payload_bytes = cursor.unpack("q")[0]
    if payload_bytes != elements * (bits // 8):
        raise ArchiveError(
            f"NDArray of shape {shape} declares {payload_bytes} payload bytes")
    values = struct.unpack(
        f"<{elements}{DTYPE_FORMATS[(code, bits)]}", cursor.take(payload_bytes))
    return shape, values


def _edges_from_csr(indptr, indices, node_count):
    """Collapse a symmetric loop-free CSR into sorted undirected edges."""
    if len(indptr) != node_count + 1 or indptr[0] != 0 or indptr[-1] != len(indices):
        raise ArchiveError("CSR indptr does not describe the stored index array")
    arcs = set()
    for tail in range(node_count):
        start, end = indptr[tail], indptr[tail + 1]
        if start > end:
            raise ArchiveError("CSR indptr is not nondecreasing")
        for head in indices[start:end]:
            if not 0 <= head < node_count:
                raise ArchiveError(f"CSR names node {head} outside the graph")
            if head == tail:
                raise ArchiveError(f"CSR has a self-loop at node {tail}")
            if (tail, head) in arcs:
                raise ArchiveError(f"CSR repeats the arc {tail}->{head}")
            arcs.add((tail, head))
    unmatched = {arc for arc in arcs if (arc[1], arc[0]) not in arcs}
    if unmatched:
        raise ArchiveError(
            f"CSR is not symmetric; {len(unmatched)} arcs have no reverse")
    return tuple(sorted(arc for arc in arcs if arc[0] < arc[1]))


def load(path):
    """Return ``(graphs, labels)`` for one released ``.bin`` archive.

    ``graphs`` is a list of ``(node_count, edges)`` pairs, with ``edges`` a
    sorted tuple of ``(u, v)`` node index pairs, ``u < v``.  ``labels`` maps each
    stored task name to a list of one float per graph, in archive order.
    """
    cursor = _Cursor(path.read_bytes())
    magic = cursor.uint64()
    if magic != ARCHIVE_MAGIC:
        raise ArchiveError(
            f"{path} starts with {magic:#018x}, not a DGL graph archive")
    version, graph_type = cursor.uint64(), cursor.uint64()
    if version != SUPPORTED_VERSION or graph_type != SUPPORTED_GRAPH_TYPE:
        raise ArchiveError(
            f"archive version {version} / graph type {graph_type} is not supported")

    cursor.seek(DIRECTORY_OFFSET)
    graph_count = cursor.uint64()
    offsets = cursor.uint64_vector()
    node_counts = cursor.uint64_vector()
    edge_counts = cursor.uint64_vector()
    if not (len(offsets) == len(node_counts) == len(edge_counts) == graph_count):
        raise ArchiveError("the graph directory vectors have inconsistent lengths")

    labels = {}
    for _ in range(cursor.uint64()):
        name = cursor.string()
        shape, values = _ndarray(cursor)
        if shape != [graph_count]:
            raise ArchiveError(
                f"label column {name!r} has shape {shape}, expected [{graph_count}]")
        if name in labels:
            raise ArchiveError(f"label column {name!r} appears twice")
        labels[name] = list(values)
    if cursor.position != offsets[0]:
        raise ArchiveError(
            f"label block ends at {cursor.position} but the first graph record "
            f"is declared at {offsets[0]}")

    graphs = []
    for index, offset in enumerate(offsets):
        cursor.seek(offset)
        indptr = _ndarray(cursor)[1]
        indices = _ndarray(cursor)[1]
        edge_ids = _ndarray(cursor)[1]
        if len(indices) != edge_counts[index] or len(edge_ids) != len(indices):
            raise ArchiveError(
                f"graph {index} stores {len(indices)} arcs, directory says "
                f"{edge_counts[index]}")
        if sorted(edge_ids) != list(range(len(edge_ids))):
            raise ArchiveError(f"graph {index} does not carry a permutation of arc ids")
        if cursor.uint64_vector() or cursor.uint64_vector():
            raise ArchiveError(f"graph {index} carries feature tensors, which are unread")
        expected_end = offsets[index + 1] if index + 1 < graph_count else len(cursor.data)
        if cursor.position != expected_end:
            raise ArchiveError(
                f"graph {index} record ends at {cursor.position}, expected {expected_end}")
        graphs.append(
            (node_counts[index], _edges_from_csr(indptr, indices, node_counts[index])))
    return graphs, labels


def adjacency(graph):
    """Neighbour sets of one ``(node_count, edges)`` graph."""
    node_count, edges = graph
    neighbours = [set() for _ in range(node_count)]
    for tail, head in edges:
        neighbours[tail].add(head)
        neighbours[head].add(tail)
    return neighbours
