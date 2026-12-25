# Copyright 2026 Athrva Pandhare
# SPDX-License-Identifier: Apache-2.0

"""Sphinx configuration for Markat documentation."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "Markat"
author = "Athrva Pandhare"
copyright = "2026, Athrva Pandhare"
version = "1.0.1"
release = "1.0.1"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "myst_parser",
    "sphinx_copybutton",
]

myst_enable_extensions = [
    "colon_fence",
    "deflist",
    "fieldlist",
]
myst_heading_anchors = 3

# Keep Read the Docs builds lightweight and fast by mocking heavy native/ML deps.
autodoc_mock_imports = [
    "markat._egraph_rs",
    "numpy",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "rich",
    "safetensors",
    "sympy",
    "torch",
]

autodoc_member_order = "bysource"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable/", None),
}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "furo"
html_title = "Markat 1.0.1"
html_logo = "assets/markat-mark.png"

html_theme_options = {
    "source_repository": "https://github.com/athrva98/markat/",
    "source_branch": "main",
    "source_directory": "docs/",
}
