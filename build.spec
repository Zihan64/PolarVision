# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec for PolarVision.
Usage (on Windows):
    pyinstaller build.spec --clean
Output at:
    dist/PolarVision/PolarVision.exe
"""
import sys
from pathlib import Path

block_cipher = None
ROOT = Path('.').resolve()

a = Analysis(
    ['main.py'],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        # Sample images used by demo mode when no camera is plugged in
        ('sample_images', 'sample_images'),
        # Uncomment to ship a trained model alongside the exe:
        # ('model.joblib', '.'),
    ],
    hiddenimports=[
        'sklearn.ensemble._forest',
        'sklearn.tree._utils',
        'sklearn.utils._cython_blas',
        'sklearn.neighbors.typedefs',
        'sklearn.neighbors.quad_tree',
        'sklearn.tree',
        'scipy.special.cython_special',
        'skimage.filters.rank.core_cy_3d',
        # Camera enumeration (Windows only, but no harm including):
        'pygrabber',
        'pygrabber.dshow_graph',
        'comtypes',
    ],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        'matplotlib',
        'tkinter',
        'tornado',
        'IPython',
        'jupyter',
        'notebook',
        'pandas',
        'sympy',
        'PIL',         # PyQt covers what we need
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='PolarVision',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                   # UPX is optional; leave off unless installed
    console=False,               # GUI app, no console window
    disable_windowed_traceback=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    # icon='polarvision/assets/icon.ico',   # uncomment once an icon exists
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='PolarVision',
)
