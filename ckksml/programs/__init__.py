"""Encrypted programs, independent of the library a model comes from.

A program receives the parameters of a fitted model (weights, trees, kernels, layers) and describes its
encrypted evaluation once, as ``forward(B, inputs, layout, group)`` over a ``ckksml.ckks.backend.Backend``.
The estimators of ``ckksml.sklearn``, ``ckksml.xgboost`` and ``ckksml.torch`` extract those parameters and
build one of these programs at ``compile``.
"""
