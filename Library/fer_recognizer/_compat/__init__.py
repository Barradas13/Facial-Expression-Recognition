"""Compatibility shims for optional/legacy model artifacts.

``models/best/top*.joblib`` bundles were serialised while ``Model/pca.py`` was
importable as the top-level module ``pca``. :mod:`fer_recognizer._compat.pca`
re-creates that module so those bundles can be loaded through
``FERModel(model_path=...)`` without the research repository on ``sys.path``.
"""
