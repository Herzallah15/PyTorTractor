"""Einsum index letters shared by the operator and the contraction code.

Quarks are labelled by ``(time slice, hadron number, quark number)`` and hadrons by
``(time slice, hadron number)``; time slice ``1`` is the sink, ``0`` the source and
``2`` a current insertion.
"""

# LapH eigenvector index of every quark
index_map = {
    (1, 0, 0): "a",
    (1, 0, 1): "b",
    (1, 0, 2): "c",
    (1, 1, 0): "d",
    (1, 1, 1): "e",
    (1, 1, 2): "f",
    (1, 2, 0): "g",
    (1, 2, 1): "h",
    (1, 2, 2): "i",
    (1, 3, 0): "j",
    (1, 3, 1): "k",
    (1, 3, 2): "l",
    (0, 0, 0): "m",
    (0, 0, 1): "n",
    (0, 0, 2): "o",
    (0, 1, 0): "p",
    (0, 1, 1): "q",
    (0, 1, 2): "r",
    (0, 2, 0): "s",
    (0, 2, 1): "t",
    (0, 2, 2): "u",
    (0, 3, 0): "v",
    (0, 3, 1): "w",
    (0, 3, 2): "x",
}

# leading (stacking) indices of the stacked mode / perambulator tensors
stack_index_map = {0: "y", 1: "z"}

# colour and sparse-grid-site indices of quarks sitting in a current insertion
SG_Cindex_map = {
    (2, 0, 0): "Z",
    (2, 0, 1): "Z",
    (2, 1, 0): "X",
    (2, 1, 1): "X",
    (2, 2, 0): "V",
    (2, 2, 1): "V",
    (2, 3, 0): "T",
    (2, 3, 1): "T",
}
SG_Xindex_map = {
    (2, 0, 0): "Y",
    (2, 0, 1): "Y",
    (2, 1, 0): "W",
    (2, 1, 1): "W",
    (2, 2, 0): "U",
    (2, 2, 1): "U",
    (2, 3, 0): "S",
    (2, 3, 1): "S",
}

spin_index_map = {
    (1, 0, 0): "A",
    (1, 0, 1): "B",
    (1, 0, 2): "C",
    (1, 1, 0): "D",
    (1, 1, 1): "E",
    (1, 1, 2): "F",
    (1, 2, 0): "G",
    (1, 2, 1): "H",
    (1, 2, 2): "I",
    (1, 3, 0): "J",
    (1, 3, 1): "K",
    (0, 0, 0): "M",
    (0, 0, 1): "N",
    (0, 0, 2): "O",
    (0, 1, 0): "P",
    (0, 1, 1): "Q",
    (0, 1, 2): "R",
    (0, 2, 0): "S",
    (0, 2, 1): "T",
    (0, 2, 2): "U",
    (0, 3, 0): "V",
    (0, 3, 1): "W",
}
MDT_index_map = {
    (1, 0): "x",
    (1, 1): "y",
    (1, 2): "z",
    (1, 3): "l",
    (0, 0): "X",
    (0, 1): "Y",
    (0, 2): "Z",
    (0, 3): "L",
}
