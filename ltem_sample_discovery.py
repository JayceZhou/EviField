"""LTEM sample discovery utilities."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

DEFAULT_IMAGE_SUFFIXES: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pt", ".pth", ".npy")
XLSX_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
WORKBOOK_REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PACKAGE_REL_NS = "{http://schemas.openxmlformats.org/package/2006/relationships}"


@dataclass(frozen=True)
class LTEMSampleBundle:
    sample_id: str
    under_path: str
    focus_path: str
    over_path: str
    color_path: str
    canonical_sample_id: str
    canonical_under_path: str
    canonical_focus_path: str
    canonical_over_path: str
    base_id: str
    group_id: str
    dmi_type: str
    inner_potential: float
    inner_potential_index: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _column_index(cell_ref: str) -> int:
    letters: List[str] = []
    for char in cell_ref:
        if char.isalpha():
            letters.append(char.upper())
        else:
            break
    index = 0
    for char in letters:
        index = index * 26 + (ord(char) - ord("A") + 1)
    return max(index - 1, 0)


def _parse_numeric(text: str) -> Any:
    stripped = text.strip()
    if stripped == "":
        return ""
    try:
        value = float(stripped)
    except ValueError:
        return stripped
    if value.is_integer():
        return int(value)
    return value


def _shared_strings(archive: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in archive.namelist():
        return []
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    strings: List[str] = []
    for item in root.findall("main:si", XLSX_NS):
        strings.append("".join(item.itertext()))
    return strings


def _resolve_sheet_path(archive: zipfile.ZipFile, sheet_name: Optional[str]) -> str:
    workbook = ET.fromstring(archive.read("xl/workbook.xml"))
    sheets = workbook.find("main:sheets", XLSX_NS)
    _require(sheets is not None and list(sheets), "Workbook does not contain any sheets.")
    selected = None
    for sheet in sheets.findall("main:sheet", XLSX_NS):
        if sheet_name is None or sheet.get("name") == sheet_name:
            selected = sheet
            break
    _require(selected is not None, f"Sheet '{sheet_name}' not found in workbook.")
    rel_id = selected.get(f"{WORKBOOK_REL_NS}id")
    _require(rel_id is not None, "Sheet is missing a relationship id.")

    rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    for relationship in rels.findall(f"{PACKAGE_REL_NS}Relationship"):
        if relationship.get("Id") != rel_id:
            continue
        target = relationship.get("Target")
        _require(target is not None, f"Workbook relationship '{rel_id}' is missing a target.")
        target = target.lstrip("/")
        return target if target.startswith("xl/") else f"xl/{target}"
    raise ValueError(f"Could not resolve sheet relationship '{rel_id}'.")


def load_xlsx_rows(path: Path, sheet_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """Read a simple XLSX sheet without external dependencies."""
    _require(path.exists(), f"XLSX file not found: {path}")
    with zipfile.ZipFile(path) as archive:
        shared = _shared_strings(archive)
        sheet_path = _resolve_sheet_path(archive, sheet_name)
        root = ET.fromstring(archive.read(sheet_path))

    rows: List[List[Any]] = []
    sheet_data = root.find("main:sheetData", XLSX_NS)
    _require(sheet_data is not None, f"Worksheet '{sheet_name or 'first'}' is missing sheetData.")
    for row in sheet_data.findall("main:row", XLSX_NS):
        values: Dict[int, Any] = {}
        for cell in row.findall("main:c", XLSX_NS):
            ref = cell.get("r", "")
            index = _column_index(ref)
            cell_type = cell.get("t")
            value_node = cell.find("main:v", XLSX_NS)
            if cell_type == "inlineStr":
                text = "".join(cell.itertext())
                value: Any = text.strip()
            elif value_node is None or value_node.text is None:
                value = ""
            elif cell_type == "s":
                shared_index = int(value_node.text)
                value = shared[shared_index]
            else:
                value = _parse_numeric(value_node.text)
            values[index] = value
        if not values:
            continue
        width = max(values) + 1
        materialized = [values.get(index, "") for index in range(width)]
        rows.append(materialized)

    _require(rows, f"Worksheet '{sheet_name or 'first'}' is empty.")
    headers = [str(item).strip() for item in rows[0]]
    records: List[Dict[str, Any]] = []
    for row in rows[1:]:
        if not any(str(item).strip() != "" for item in row):
            continue
        record = {headers[index]: row[index] if index < len(row) else "" for index in range(len(headers))}
        records.append(record)
    return records


def _sample_id_from_value(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _index_ltem_directory(directory: Path, suffixes: Sequence[str]) -> Dict[str, Path]:
    allowed = {suffix.lower() for suffix in suffixes}
    indexed: Dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in allowed:
            indexed[path.stem] = path
    return indexed


def _labels_path_for_root(root: Path) -> Optional[Path]:
    candidates = [
        root / "labels.xlsx",
        root.parent / "labels.xlsx",
        root.parent.parent / "labels.xlsx",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def discover_ltem_sample_bundles(
    root: Path,
    image_suffixes: Sequence[str] = DEFAULT_IMAGE_SUFFIXES,
    labels_path: Optional[Path] = None,
) -> List[LTEMSampleBundle]:
    """Discover LTEM samples and pair each sample with its zero-inner-potential canonical target."""
    color_dir = root / "color"
    over_dir = root / "O"
    under_dir = root / "U"
    focus_dir = root / "I"
    for directory in (color_dir, over_dir, under_dir, focus_dir):
        _require(directory.exists(), f"Expected LTEM subdirectory at {directory}.")

    color_files = _index_ltem_directory(color_dir, image_suffixes)
    over_files = _index_ltem_directory(over_dir, image_suffixes)
    under_files = _index_ltem_directory(under_dir, image_suffixes)
    focus_files = _index_ltem_directory(focus_dir, image_suffixes)
    sample_ids = sorted(set(color_files) & set(over_files) & set(under_files) & set(focus_files))
    _require(sample_ids, f"No matched LTEM samples found under {root}.")

    resolved_labels_path = labels_path or _labels_path_for_root(root)
    label_rows = load_xlsx_rows(resolved_labels_path) if resolved_labels_path is not None else []
    labels_by_sample_id: Dict[str, Dict[str, Any]] = {}
    for row in label_rows:
        sample_id = _sample_id_from_value(row.get("Number", ""))
        if sample_id != "":
            labels_by_sample_id[sample_id] = row

    inner_values = sorted(
        {
            float(labels_by_sample_id[sample_id].get("InnerPotential", 0.0))
            for sample_id in sample_ids
            if sample_id in labels_by_sample_id
        }
        or {0.0}
    )
    inner_to_index = {value: index for index, value in enumerate(inner_values)}

    sample_entries: Dict[str, Dict[str, Any]] = {}
    for sample_id in sample_ids:
        row = labels_by_sample_id.get(sample_id, {})
        inner_potential = float(row.get("InnerPotential", 0.0) or 0.0)
        base_id = sample_id[:-2] if len(sample_id) > 2 else sample_id
        group_suffix = sample_id[-1] if sample_id else "0"
        group_id = f"{base_id}{group_suffix}"
        sample_entries[sample_id] = {
            "sample_id": sample_id,
            "under_path": str(under_files[sample_id]),
            "focus_path": str(focus_files[sample_id]),
            "over_path": str(over_files[sample_id]),
            "color_path": str(color_files[sample_id]),
            "base_id": base_id,
            "group_id": group_id,
            "dmi_type": str(row.get("DMI type", "")),
            "inner_potential": inner_potential,
            "inner_potential_index": inner_to_index.get(inner_potential, 0),
        }

    canonical_by_group: Dict[str, Dict[str, Any]] = {}
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for entry in sample_entries.values():
        grouped.setdefault(entry["group_id"], []).append(entry)
    for group_id, entries in grouped.items():
        entries_sorted = sorted(entries, key=lambda item: (abs(item["inner_potential"]), item["sample_id"]))
        canonical_by_group[group_id] = entries_sorted[0]

    bundles: List[LTEMSampleBundle] = []
    for sample_id in sample_ids:
        entry = sample_entries[sample_id]
        canonical = canonical_by_group[entry["group_id"]]
        bundles.append(
            LTEMSampleBundle(
                sample_id=entry["sample_id"],
                under_path=entry["under_path"],
                focus_path=entry["focus_path"],
                over_path=entry["over_path"],
                color_path=entry["color_path"],
                canonical_sample_id=canonical["sample_id"],
                canonical_under_path=canonical["under_path"],
                canonical_focus_path=canonical["focus_path"],
                canonical_over_path=canonical["over_path"],
                base_id=entry["base_id"],
                group_id=entry["group_id"],
                dmi_type=entry["dmi_type"],
                inner_potential=entry["inner_potential"],
                inner_potential_index=entry["inner_potential_index"],
            )
        )
    return bundles
