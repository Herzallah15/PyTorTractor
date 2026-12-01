"""Numerical evaluation of correlators.

``correlator``  ``PyCorrTorch``: correlator of general operators
``factorized``  the factorized engine (default)
``single``      stacked engine: ``PyCorrTorch_SingleCor``, one product of single-hadron operators
``plan``        stacked engine: time-independent description of the tensors of a cluster
``settings``    choice of the engine
``paths``       cached einsum contraction paths
``cache``       reuse of clustered diagrams, cluster layouts, operator terms and prepared correlators
``helpers``     small bookkeeping helpers
"""
