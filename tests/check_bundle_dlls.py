from pathlib import Path
import pefile

root = Path('dist/ResearchAgent/_internal')
local = {p.name.lower(): p for p in (root/'PySide6').glob('*.dll')}
local.update({p.name.lower(): p for p in (root/'shiboken6').glob('*.dll')})
local.update({p.name.lower(): p for p in root.glob('*.dll')})
exports = {}
for name, path in local.items():
    pe = pefile.PE(str(path), max_symbol_exports=100000)
    exports[name] = {e.name for e in pe.DIRECTORY_ENTRY_EXPORT.symbols} if hasattr(pe, 'DIRECTORY_ENTRY_EXPORT') else set()
sources = list((root/'PySide6').glob('Qt*.pyd'))+list((root/'PySide6').glob('Qt6*.dll'))+[root/'PySide6/pyside6.abi3.dll']
missing = []
for path in sources:
    pe = pefile.PE(str(path))
    for module in getattr(pe, 'DIRECTORY_ENTRY_IMPORT', []):
        name = module.dll.decode().lower()
        if name in exports:
            for item in module.imports:
                if item.name and item.name not in exports[name]:
                    missing.append((path.name, name, item.name.decode()))
print(missing[:100])
