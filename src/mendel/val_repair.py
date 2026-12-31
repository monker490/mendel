"""Validation URL repairs recorded after the failed baseline download."""

from __future__ import annotations

from typing import Any

# Working URLs from the Met object records, checked on Dec 31, 2026.
VAL_URL_REPLACEMENTS = {
    38112: "https://images.metmuseum.org/CRDImages/as/original/DP-47104-001.jpg",
    38243: "https://images.metmuseum.org/CRDImages/as/original/DP-47676-001.jpg",
    47721: "https://images.metmuseum.org/CRDImages/as/original/LC-23_225_204-002.JPG",
    47928: "https://images.metmuseum.org/CRDImages/as/original/LC-23_225_222ab-001.JPG",
    47968: "https://images.metmuseum.org/CRDImages/as/original/LC-23_225_205-001.JPG",
    48789: "https://images.metmuseum.org/CRDImages/as/original/DP-46641-001_group.jpg",
    52933: "https://images.metmuseum.org/CRDImages/as/original/DP-48145-001.jpg",
    55295: "https://images.metmuseum.org/CRDImages/as/original/DP-45145-002.jpg",
    55425: "https://images.metmuseum.org/CRDImages/as/original/DP-46740-001.jpg",
    57336: "https://images.metmuseum.org/CRDImages/as/original/DP-41815-002.jpg",
    59025: "https://images.metmuseum.org/CRDImages/as/original/DP-47672-002.jpg",
    60634: "https://images.metmuseum.org/CRDImages/as/original/DP-47497-002.jpg",
    60636: "https://images.metmuseum.org/CRDImages/as/original/DP-47130-002.jpg",
    61012: "https://images.metmuseum.org/CRDImages/as/original/DP-47911-001.jpg",
    61304: "https://images.metmuseum.org/CRDImages/as/original/DP-46048-001.jpg",
    61537: "https://images.metmuseum.org/CRDImages/as/original/DP-47912-001.jpg",
    63745: "https://images.metmuseum.org/CRDImages/as/original/LC-1975_268_673-677_003.jpg",
    65662: "https://images.metmuseum.org/CRDImages/as/original/LC-30_75_.918_Front.jpg",
    68581: "https://images.metmuseum.org/CRDImages/as/original/LC-30_75_103_cts-003.jpg",
    69871: "https://images.metmuseum.org/CRDImages/as/original/LC-49_6_5_obverse.jpg",
    69903: "https://images.metmuseum.org/CRDImages/as/original/LC-49_32_128_F.jpg",
    192772: "https://images.metmuseum.org/CRDImages/es/original/DP-45806-001.jpg",
    193500: "https://images.metmuseum.org/CRDImages/es/original/DP-45674-001.jpg",
    193629: "https://images.metmuseum.org/CRDImages/es/original/DP-46768-001.jpg",
    195789: "https://images.metmuseum.org/CRDImages/es/original/DP-47244-001.jpg",
    195791: "https://images.metmuseum.org/CRDImages/es/original/DP-47246-001.jpg",
    195915: "https://images.metmuseum.org/CRDImages/es/original/DP-45521-001.jpg",
    195976: "https://images.metmuseum.org/CRDImages/es/original/DP-42891-001.jpg",
    201772: "https://images.metmuseum.org/CRDImages/es/original/DP-46385-001.jpg",
    205727: "https://images.metmuseum.org/CRDImages/es/original/DP-45889-001.jpg",
    205815: "https://images.metmuseum.org/CRDImages/es/original/DP-46785-001.jpg",
    206234: "https://images.metmuseum.org/CRDImages/es/original/DP-45191-001.jpg",
    219019: "https://images.metmuseum.org/CRDImages/es/original/DP-45240-017.jpg",
    222968: "https://images.metmuseum.org/CRDImages/es/original/DP-45230-013.jpg",
    227201: "https://images.metmuseum.org/CRDImages/es/original/DP-45233-001.jpg",
    240536: "https://images.metmuseum.org/CRDImages/gr/original/LC-74_51_947.jpg",
    244069: "https://images.metmuseum.org/CRDImages/gr/original/DP-29059-001.jpg",
    244133: "https://images.metmuseum.org/CRDImages/gr/original/DP-29062-003.jpg",
    435824: "https://images.metmuseum.org/CRDImages/ep/original/DP-46034-001.jpg",
    463086: "https://images.metmuseum.org/CRDImages/md/original/DP-47255-002.jpg",
    467463: "https://images.metmuseum.org/CRDImages/md/original/DP-47656-001.jpg",
    468108: "https://images.metmuseum.org/CRDImages/md/original/DP-45224-001.jpg",
    547867: "https://images.metmuseum.org/CRDImages/eg/original/DP-46289-001.jpg",
    547923: "https://images.metmuseum.org/CRDImages/eg/original/DP-44974-001.jpg",
    547938: "https://images.metmuseum.org/CRDImages/eg/original/DP-45968-001.jpg",
    551990: "https://images.metmuseum.org/CRDImages/eg/original/LC-26_10_105-EGDP041523.jpg",
    554389: "https://images.metmuseum.org/CRDImages/eg/original/LC-16_2_33-EGDP042139.jpg",
    555798: "https://images.metmuseum.org/CRDImages/eg/original/LC-04_18_5-EGDP041611.jpg",
    737798: "https://images.metmuseum.org/CRDImages/as/original/DP-38294-002.jpg",
}

VAL_EXCLUDED_OBJECT_IDS = frozenset(
    {
        64448,
        255991,
        256009,
        256025,
        256026,
        283227,
        324459,
        324462,
        324464,
        324478,
        895471,
    }
)


def repair_val_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace recovered validation URLs and drop objects with no published image."""
    repaired: list[dict[str, Any]] = []
    for record in records:
        object_id = int(record["object_id"])
        if object_id in VAL_EXCLUDED_OBJECT_IDS:
            continue
        row = dict(record)
        replacement = VAL_URL_REPLACEMENTS.get(object_id)
        if replacement:
            row["image_url"] = replacement
        repaired.append(row)
    return repaired
