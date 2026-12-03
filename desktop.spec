# Native desktop portable build. Source copies are included only for reproducible exports.
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
)

root = Path(SPECPATH)
from research_agent import APP_NAME, __version__

version = (*map(int, __version__.split(".")), 0)
version_info = VSVersionInfo(
    ffi=FixedFileInfo(filevers=version, prodvers=version, mask=63, flags=0, OS=0x40004,
                      fileType=1, subtype=0, date=(0, 0)),
    kids=[
        StringFileInfo([StringTable("080404b0", [
            StringStruct("FileDescription", f"{APP_NAME} · 数据分析工作台"),
            StringStruct("FileVersion", __version__),
            StringStruct("OriginalFilename", "ResearchAgent.exe"),
            StringStruct("ProductName", APP_NAME),
            StringStruct("ProductVersion", __version__),
        ])]),
        VarFileInfo([VarStruct("Translation", [2052, 1200])]),
    ],
)
binaries = []
datas = [(str(path), 'research_agent') for path in (root/'research_agent').glob('*.py')]
icon = root/'research_agent'/'app_icon.ico'
datas.append((str(icon), 'research_agent'))
datas += [(str(path), 'research_agent/guide_assets') for path in (root/'research_agent'/'guide_assets').iterdir()
          if path.suffix in {'.png', '.csv'}]
for package in ['numpy','pandas','scipy','statsmodels','matplotlib','seaborn','openpyxl','xlrd','pyreadstat','pydantic','scikit-learn','wordcloud','xgboost','lightgbm','catboost','python-docx','reportlab']:
    datas += copy_metadata(package)
datas += collect_data_files('matplotlib')
datas += collect_data_files('statsmodels')
datas += collect_data_files('docx')
datas += collect_data_files('reportlab', includes=['fonts/*'])
hidden = collect_submodules('statsmodels', filter=lambda name: '.tests' not in name and '.conftest' not in name)
hidden += collect_submodules('sklearn.decomposition', filter=lambda name: '.tests' not in name)
hidden += collect_submodules('sklearn', filter=lambda name: '.tests' not in name and '.conftest' not in name and '.experimental' not in name)
for package in ['wordcloud','xgboost','lightgbm','catboost']:
    datas += collect_data_files(package)
    binaries += collect_dynamic_libs(package)
hidden += ['openpyxl', 'xlrd', 'scipy.stats._stats_py', 'sklearn.utils._cython_blas', 'research_agent.selftest',
           'matplotlib.backends.backend_svg', 'matplotlib.backends.backend_pdf', 'matplotlib.backends.backend_agg']
a = Analysis([str(root/'desktop_app.py')], pathex=[str(root)], binaries=binaries, datas=datas,
    hiddenimports=hidden, hookspath=[], runtime_hooks=[],
    excludes=['streamlit','playwright','PySide6.QtWebEngineCore','PySide6.QtWebEngineWidgets','PySide6.QtWebEngineQuick',
              'PySide6.QtPdf','PySide6.QtPdfWidgets','IPython','notebook','pytest','tkinter','factor_analyzer','plotly','bokeh'],
    noarchive=False)
# Do not collect similarly named DLLs from the author's Codex toolchain PATH.
# In particular, Qt needs the Windows ICU ABI; Poppler's ICU has versioned
# exports and must never replace the operating system's implementation.
a.binaries = [entry for entry in a.binaries if 'windowsapps' not in entry[1].lower()]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='ResearchAgent', debug=False, icon=str(icon), version=version_info,
    bootloader_ignore_signals=False, strip=False, upx=False, console=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='ResearchAgent')
