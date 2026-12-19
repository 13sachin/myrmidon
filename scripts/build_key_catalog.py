#!/usr/bin/env python3
"""Build the shipped key catalogs: every key an engine reads, from the engine itself.

GROMACS: the keys and defaults are what `gmx grompp` writes to mdout.mdp for an empty mdp
(tests/fixtures/gromacs/mdout_<version>_defaults.mdp); the obsolete and renamed keys are
the ones grompp's readir.cpp replaces; units and the keys grompp writes only when their
feature is on come from the shipped mdp-options corpus.

CPMD: the keywords, their sections and options are the manual's `\\keyword` entries; the
other spellings CPMD accepts, and the keywords a build accepts that its manual does not
describe, are read from the input parsers that dispatch on them.

    scripts/build_key_catalog.py gromacs --readir SRC/gmxpreprocess/readir.cpp
    scripts/build_key_catalog.py cpmd --cpmd CPMD_SOURCE_TREE --commit HASH
    scripts/build_key_catalog.py … --check     # rebuild and compare, write nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / "src" / "myrmidon" / "knowledge" / "catalog"
DOCS = ROOT / "src" / "myrmidon" / "knowledge" / "docs"
FIXTURES = ROOT / "tests" / "fixtures" / "gromacs"

#: The CPMD sections whose parser dispatches on keyword_contains, and the parser (its file,
#: and the subroutine where a file reads several sections): a keyword of one of these
#: sections the catalog lacks is one CPMD itself does not read.
CPMD_PARSERS = {
    "CPMD": ("control_utils.mod.F90", None),
    "SYSTEM": ("sysin_utils.mod.F90", None),
    "DFT": ("dftin_utils.mod.F90", None),
    "MIMIC": ("mimic_wrapper.mod.F90", None),
    "ATOMS": ("ratom_utils.mod.F90", None),
    "VDW": ("vdwin_utils.mod.F90", "vdwin"),
    "PROP": ("propin_utils.mod.F90", "propin"),
    "LINRES": ("lr_in_utils.mod.F90", "lr_in"),
    "TDDFT": ("lr_in_utils.mod.F90", "tddft_input"),
    "PIMD": ("pi_cntl_utils.mod.F90", "pi_cntl"),
}
#: a manual keyword that opens a block its own END line closes (CONSTRAINTS ... END
#: CONSTRAINTS): catalogued by its opening words, marked a block
_BLOCK = re.compile(r"^(.*?)\s*\.\.\.\s*END\b.*$")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(key: str) -> str:
    return key.strip().lower().replace("-", "_")


# --- GROMACS --------------------------------------------------------------------------


def mdout_keys(text: str) -> list[dict]:
    """Keys in mdout order, each with its default and the comment heading it sits under."""
    keys, group, after_blank = [], "", True
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            after_blank = True
            continue
        if stripped.startswith(";"):
            if after_blank:
                group = stripped.lstrip("; ").strip().lower()
            after_blank = False
            continue
        after_blank = False
        name, _, value = line.partition("=")
        keys.append({"name": name.strip(), "default": value.strip(), "group": group})
    return keys


def readir_replacements(text: str) -> tuple[list[str], dict[str, str]]:
    """grompp's replace_inp_entry calls: obsolete keys (replaced by nothing) and renames."""
    obsolete, renamed = [], {}
    for old, new in re.findall(r'replace_inp_entry\(inp,\s*"([^"]+)",\s*(nullptr|"[^"]+")\)',
                               text):
        if new == "nullptr":
            obsolete.append(old)
        else:
            renamed[old] = new.strip('"')
    return obsolete, renamed


def corpus_options(path: Path) -> dict[str, dict]:
    """The mdp-options corpus by option name: locator, unit, and default when stated."""
    out = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        name = record["section"].removeprefix("mdp option ")
        if name == "general":
            continue
        head = record["text"][len(name):].lstrip()
        default = re.match(r"\(([^)]*)\)", head)
        unit = re.search(r"^(?:\([^)]*\)\s*)?\[([^\]]+)\]", head)
        out[name] = {"doc": record["locator"], "sha256": record["sha256"],
                     "unit": unit.group(1) if unit else "",
                     "default": default.group(1) if default else None}
    return out


def mdp_value_kinds(readir: str) -> dict[str, str]:
    """Scalar types from readir.cpp and list/conditional types from the mdp options."""
    readers = {"get_eint": "integer", "get_eint64": "integer", "get_ereal": "number",
               "get_eeenum": "enumeration", "setStringEntry": "text"}
    kinds = {_canonical(name): readers[reader] for reader, name in re.findall(
        r'\b(get_eint64|get_eint|get_ereal|get_eeenum|setStringEntry)\(\s*&?inp,\s*"([^"]+)"',
        readir)}
    # String entries parsed as lists by readir.cpp, and options of the conditional
    # readers (readpull.cpp, readrot.cpp, AWH and the applied-forces modules).
    groups = {
        "number_list": """tau-t ref-t compressibility ref-p annealing-time annealing-temp
            wall-density fep-lambdas mass-lambdas coul-lambdas vdw-lambdas bonded-lambdas
            restraint-lambdas temperature-lambdas init-lambda-weights accelerate deform
            electric-field-x electric-field-y electric-field-z pull-group1-weights
            pull-coord1-origin pull-coord1-vec rot-vec0 rot-pivot0""",
        "integer_list": "annealing-npoints pull-coord1-groups",
        "enumeration_list": "annealing freezedim pull-coord1-dim mts-level2-forces",
        "text_list": """comm-grps compressed-x-grps energygrps energygrp-table tc-grps
            QMMM-grps energygrp-excl wall-atomtype acc-grps freezegrps user1-grps user2-grps""",
        "integer": """awh-nbias awh-nsamples-update awh-nstout awh-nstsample awh-seed
            awh1-dim1-coord-index awh1-ndim awh1-share-group iontype0-in-a iontype0-in-b
            pull-group1-pbcatom pull-ncoords pull-ngroups pull-nstfout pull-nstxout
            rot-ngroups rot-nstrout rot-nstsout rot-potfit-nsteps0
            density-guided-simulation-nst""",
        "number": """awh1-dim1-cover-diameter awh1-dim1-diffusion awh1-dim1-end
            awh1-dim1-force-constant awh1-dim1-start awh1-error-init
            awh1-target-beta-scaling awh1-target-cutoff pull-constr-tol pull-coord1-init
            pull-coord1-k pull-coord1-kb pull-coord1-rate pull-cylinder-r
            rot-eps0 rot-k0 rot-min-gauss0 rot-potfit-step0 rot-rate0 rot-slab-dist0
            density-guided-simulation-adaptive-force-scaling-time-constant
            density-guided-simulation-force-constant
            density-guided-simulation-gaussian-transform-spreading-range-in-multiples-of-width
            density-guided-simulation-gaussian-transform-spreading-width""",
        "enumeration": """awh-potential awh-share-multisim awh1-dim1-coord-provider
            awh1-equilibrate-histogram awh1-growth awh1-target awh1-user-data
            lmc-mc-move pull-coord1-geometry pull-coord1-start pull-coord1-type
            pull-fout-average pull-pbc-ref-prev-step-com pull-print-com pull-print-components
            pull-print-ref-value pull-xout-average rot-fit-method0 rot-massw0 rot-type0
            density-guided-simulation-active density-guided-simulation-adaptive-force-scaling
            density-guided-simulation-atom-spreading-weight
            density-guided-simulation-normalize-densities
            density-guided-simulation-similarity-measure""",
        "text": """iontype0-name pull-coord1-potential-provider pull-group1-name rot-group0
            density-guided-simulation-group density-guided-simulation-reference-density-filename""",
        "comma_number_list": """density-guided-simulation-shift-vector
            density-guided-simulation-transformation-matrix""",
    }
    for kind, names in groups.items():
        kinds.update((_canonical(name), kind) for name in names.split())
    # The manual also indexes some enumeration values as options, e.g. table and
    # expanded. No standalone value type is established for those entries.
    return kinds


def gromacs_catalog(version: str, readir: Path) -> dict:
    mdout = FIXTURES / f"mdout_{version}_defaults.mdp"
    corpus_path = DOCS / f"gromacs-{version}-mdp-options.jsonl"
    corpus = corpus_options(corpus_path)
    parser = readir.read_text()
    obsolete, renamed = readir_replacements(parser)
    kinds = mdp_value_kinds(parser)
    # the manual's anchors sometimes drop the separator grompp's spelling has (vdwtype)
    by_letters = {_canonical(name).replace("_", ""): name for name in corpus}
    keys: dict[str, dict] = {}
    for key in mdout_keys(mdout.read_text()):
        doc = corpus.get(by_letters.get(_canonical(key["name"]).replace("_", ""), ""), {})
        keys[_canonical(key["name"])] = {
            "name": key["name"], "default": key["default"], "group": key["group"],
            "unit": doc.get("unit", ""), "doc": doc.get("doc", ""),
        }
    gone = {_canonical(k) for k in obsolete} | {_canonical(k) for k in renamed}
    written = {k.replace("_", "") for k in keys}
    for name in sorted(corpus):
        canonical = _canonical(name)
        if canonical in gone or canonical.replace("_", "") in written:
            continue
        doc = corpus[name]
        keys[canonical] = {"name": name, "default": doc["default"], "group": "",
                           "unit": doc["unit"], "doc": doc["doc"], "written": False}
    for name, key in keys.items():
        if name in kinds:
            key["value_kind"] = kinds[name]
    first_doc = next(iter(corpus.values()))
    return {
        "engine": "gromacs",
        "key_syntax": "flat",
        "version": version,
        "sources": [
            {"kind": "engine_output",
             "text": f"mdout.mdp written by gmx grompp {version} for an empty mdp: every key "
                     "grompp reads and its default",
             "locator": f"tests/fixtures/gromacs/{mdout.name}", "sha256": _sha(mdout)},
            {"kind": "engine_source",
             "text": f"GROMACS {version} src/gromacs/gmxpreprocess/readir.cpp: the obsolete "
                     "and renamed mdp entries grompp replaces, and scalar input types",
             "locator": "https://gitlab.com/gromacs/gromacs/-/blob/v"
                        f"{version}/src/gromacs/gmxpreprocess/readir.cpp",
             "sha256": _sha(readir)},
            {"kind": "engine_manual",
             "text": f"GROMACS {version} mdp options: units, and the keys grompp writes only "
                     "when their feature is on, and list and conditional input types",
             "locator": first_doc["doc"].split("#")[0], "sha256": first_doc["sha256"]},
        ],
        "obsolete": sorted(_canonical(k) for k in obsolete),
        "renamed": {_canonical(k): v for k, v in sorted(renamed.items())},
        "keys": keys,
    }


# --- CPMD -----------------------------------------------------------------------------


def _groups(text: str, start: int, n: int) -> tuple[list[str], int]:
    """`n` brace groups from `start`; `\\{` and `\\}` are literal braces."""
    out, i = [], start
    for _ in range(n):
        while text[i] != "{":
            i += 1
        depth, j = 0, i
        while True:
            if text[j] == "\\":
                j += 2
                continue
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append(text[i + 1:j])
        i = j + 1
    return out, i


def _latex(s: str) -> str:
    s = s.replace("\\_", "_").replace("\\&", "&").replace("\\{", "{").replace("\\}", "}")
    s = re.sub(r"\\(?:bf|it|em|tt)\b\s*", "", s)
    s = re.sub(r"\$([^$]*)\$", r"\1", s)
    s = re.sub(r"\\(?:dots|ldots)\b", "...", s)
    return re.sub(r"\s+", " ", s).strip()


def manual_keywords(text: str) -> list[dict]:
    out = []
    for m in re.finditer(r"\\keyword\{", text):
        (name, required, optional, args, section), end = _groups(text, m.start() + 8, 5)
        desc = text[end:end + 4000]
        nxt = desc.find("\\keyword{")
        desc = desc[:nxt] if nxt >= 0 else desc
        default = re.search(r"\\defaultvalue\{([^}]*)\}", desc)
        line = text.count("\n", 0, m.start()) + 1
        for sec in re.findall(r"&([A-Z]+)", _latex(section)):
            out.append({"name": _latex(name), "section": sec,
                        "options": " ".join(x for x in (_latex(required), _latex(optional),
                                                         _latex(args)) if x),
                        "default": _latex(default.group(1)) if default else None,
                        "line": line})
    return out


_CALL = re.compile(r"keyword_contains\(\s*line\s*,([^()]*)\)", re.I)
_BRANCH = re.compile(r"^( *)(?:else *if|elseif|if) *\(", re.I)


def parser_keywords(text: str) -> list[tuple[int, list[tuple[str, ...]]]]:
    """The keywords a section parser dispatches on: each branch at the level where it
    checks for &END, with its line and the words (in the parser's order) any one set of
    which selects it."""
    lines = text.splitlines()
    level = next(len(m.group(1)) for line in lines
                 if (m := _BRANCH.match(line)) and "'&END'" in line.upper())
    out = []
    for i, line in enumerate(lines):
        m = _BRANCH.match(line)
        if not m or len(m.group(1)) != level:
            continue
        statement, j = line, i
        while statement.rstrip().endswith("&"):
            j += 1
            statement = statement.rstrip()[:-1] + " " + lines[j].strip().lstrip("&")
        alts = []
        for call in _CALL.findall(statement):
            parts = [p.strip() for p in call.split(",")]
            word = parts[0].strip("'\"").upper()
            kw = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
            kw = {k.strip().lower(): v.strip().strip("'\"").upper() for k, v in kw.items()}
            alts.append(tuple(w for w in (word, kw.get("and")) if w))
            if "alias" in kw:
                alts.append((kw["alias"],))
        if alts and alts[0] != ("&END",):
            out.append((i + 1, alts))
    return out


def _subroutine(text: str, name: str | None) -> str:
    """The text of one subroutine of a source file (its contained procedures with it); the
    whole file when no name is given."""
    if name is None:
        return text
    start = re.search(rf"^\s*SUBROUTINE\s+{name}\b", text, re.M | re.I)
    end = re.search(rf"^\s*END\s+SUBROUTINE\s+{name}\b", text, re.M | re.I)
    return text[start.start():end.end()]


def _parser_sources(cpmd: Path) -> list[Path]:
    return [cpmd / "src" / f for f in sorted({f for f, _ in CPMD_PARSERS.values()})]


def cpmd_catalog(cpmd: Path, commit: str) -> dict:
    manual = cpmd / "doc" / "manual" / "manual.tex"
    entries = manual_keywords(manual.read_text())
    for e in entries:
        block = _BLOCK.match(e["name"])
        e["block"] = block is not None
        e["name"] = block.group(1) if block else e["name"]
    branches = {sec: parser_keywords(_subroutine(
        (cpmd / "src" / f).read_text(errors="replace"), sub))
        for sec, (f, sub) in CPMD_PARSERS.items()}
    named = {(e["section"], frozenset(e["name"].split())) for e in entries}
    keys: dict[str, dict] = {}
    claimed: set[tuple[str, int]] = set()
    for e in entries:
        words = frozenset(e["name"].split())
        aliases = set()
        for line, alts in branches.get(e["section"], ()):
            sets = [frozenset(a) for a in alts]
            if any(s == words for s in sets):
                aliases |= {" ".join(a) for a in alts if frozenset(a) != words}
            # the parser tests fewer words than the manual names (POISSON for POISSON
            # SOLVER), or one of the keyword's options with it (NOSE IONS for NOSE)
            if any(s <= words and (e["section"], s) not in named or words <= s
                   for s in sets):
                aliases |= {" ".join(a) for a, s in zip(alts, sets, strict=True)
                            if s < words and (e["section"], s) not in named}
                claimed.add((e["section"], line))
        keys.setdefault(f"{e['section']}/{e['name']}", {
            "name": e["name"], "section": e["section"], "options": e["options"],
            "default": e["default"], "aliases": sorted(aliases),
            "doc": f"doc/manual/manual.tex:{e['line']}",
            **({"block": True} if e["block"] else {}),
        })
    # what the parser accepts and the manual does not describe (a fork's own keywords)
    for sec, found in branches.items():
        for line, alts in found:
            name = " ".join(alts[0])
            if (sec, line) in claimed or f"{sec}/{name}" in keys:
                continue
            keys[f"{sec}/{name}"] = {
                "name": name, "section": sec, "options": "", "default": None,
                "aliases": sorted({" ".join(a) for a in alts[1:]}),
                "doc": f"src/{CPMD_PARSERS[sec][0]}:{line}",
            }
    # a keyword only the parser names that the manual's text closes with its own END line
    # (a block the parser reads in a subroutine of its own: EMPIRICAL CORRECTION); a keyword
    # the manual describes is a block only as its entry says
    text = manual.read_text()
    for key in keys.values():
        if key["doc"].startswith("src/") and re.search(
                rf"\bEND\s+{re.escape(key['name'])}\b", text):
            key["block"] = True
    version = re.search(r"CPMD (\d+\.\d+)", (cpmd / "configure.sh").read_text())
    tree = f"https://gitlab.com/mimic-project/cpmd/-/tree/{commit}"
    return {
        "engine": "cpmd",
        "key_syntax": "sectioned",
        "version": version.group(1) if version else "unknown",
        "sources": [
            {"kind": "engine_manual",
             "text": "the CPMD manual's \\keyword entries, every section it documents",
             "locator": f"{tree}/doc/manual/manual.tex", "sha256": _sha(manual)},
            {"kind": "engine_source",
             "text": "CPMD's input parsers, for the other spellings each keyword accepts and "
                     "the keywords each section reads: "
                     + ", ".join(p.name for p in _parser_sources(cpmd)),
             "locator": f"{tree}/src",
             "sha256": hashlib.sha256(b"".join(
                 p.read_bytes() for p in _parser_sources(cpmd))).hexdigest()},
        ],
        "obsolete": [],
        "renamed": {},
        "parsed_sections": sorted(CPMD_PARSERS),
        "keys": dict(sorted(keys.items())),
    }


#: how a run of each engine divides among ranks and threads, and how a QM step's cost scales:
#: constants of the engine that its source and manual do not state as a table
DECOMPOSITION = {
    "gromacs": {
        # about the fewest atoms a domain decomposition's rank can hold before communication
        # outweighs its share of the forces; what a smaller system's cores do instead is thread
        "atoms_per_rank": 500,
        "thread_counts": [1, 2, 4, 8, 16, 32, 64],
        # a rank count with a larger prime factor cannot be split into near-cubic domains
        "dd_primes": [2, 3, 5, 7],
        "single_rank_integrators": ["l-bfgs"],
    },
    "cpmd": {
        # one thread per rank: on a 128-core node whose scheduler counts hardware threads,
        # coupled runs laid out as CPMD ranks of two threads take about ten times as long per
        # SCF iteration as runs of one-thread ranks at about twice the ranks; their meshes
        # differ (108 to 112 against 140 planes along x), so the cause is not isolated. Where
        # the mesh's planes are fewer than the cores, the planes bound the ranks and the
        # other cores stay idle
        "thread_counts": [1],
        "fft_primes": [2, 3, 5, 7],
        "dd_primes": [2, 3, 5, 7],
        # one rank in this many goes to the MM partner: the QM half dominates a coupled step
        "mm_share": 6,
        # one Born-Oppenheimer step's work over N plane waves and n electrons: the orbitals'
        # FFTs, fft_weight * n * N * ln N, and their orthogonalisation, orthogonalisation_weight
        # * n^2 * N; N = planewave_prefactor * V * E^(3/2) (V in bohr^3, E in Ry), the
        # Gamma-point half sphere CPMD prints as NUMBER OF PLANE WAVES FOR WAVEFUNCTION CUTOFF
        # (31496 at 6370.5 bohr^3 and 70 Ry, 48091 at 9727.3, tests/fixtures/cpmd/
        # mimic_nve_test.out and mimic_nve_finished.out). The weights are unmeasured; the
        # seconds scale well short of linearly in cores once ranks approach the mesh's planes
        "qm_step_cost": {"planewave_prefactor": 0.008443, "fft_weight": 1.0,
                         "orthogonalisation_weight": 1.0, "cores": -0.5},
        # a wavefunction optimised from a cold start takes about this many extrapolated BO
        # steps' worth of iterations
        "single_point_steps": 10,
        # what recpnew compares with a potential's &ATOM XC code modulo 100 under the XC
        # driver: 10 * exchange + correlation, each libxc name's part as
        # cp_xc_env_get_pseudo_code assigns it (cp_xc_utils.mod.F90, constants func.mod.F90);
        # a second exchange makes it -1, a second correlation 0; a name it lacks adds nothing.
        # The Slater alpha must agree within salpha_tolerance of salpha (dftin default 2/3).
        # A mismatch is a printed WARNING; the run proceeds.
        "xc_pseudo_codes": {
            "exchange": {"GGA_X_B88": 1, "GGA_X_OPTX": 6, "GGA_X_PBE": 3, "GGA_X_PBE_R": 4,
                         "GGA_X_REVPBE": 4},
            "correlation": {"GGA_C_LYP": 2, "GGA_C_P86": 1, "GGA_C_PBE": 4},
            "both": {"GGA_XC_BLYP": [1, 2], "GGA_XC_BP86": [1, 1], "GGA_XC_BP": [1, 1],
                     "GGA_XC_OLYP": [6, 2], "GGA_XC_OPBE": [6, 4], "GGA_XC_PBE": [3, 4],
                     "GGA_XC_PBE_R": [4, 4], "GGA_XC_REVPBE": [4, 4]},
            "salpha": 0.6666666666666666,
            "salpha_tolerance": 1.0e-4,
            "source": "https://gitlab.com/mimic-project/cpmd/-/blob/72922c3/src/cp_xc_utils.mod.F90",
        },
    },
}


def write(catalog: dict, check: bool) -> str:
    target = DST / f"{catalog['engine']}-{catalog['version']}.yaml"
    keys = catalog.pop("keys")
    catalog = {**catalog, "decomposition": DECOMPOSITION[catalog["engine"]], "keys": keys}
    text = ("# Generated by scripts/build_key_catalog.py: do not edit.\n"
            + yaml.safe_dump(catalog, sort_keys=False, allow_unicode=True, width=100))
    state = ("new" if not target.exists()
             else "unchanged" if target.read_text() == text else "CHANGED")
    if not check:
        DST.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    return f"{state:10s} {target.name}: {len(catalog['keys'])} keys"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["gromacs", "cpmd"])
    ap.add_argument("--version", default="2021.6", help="GROMACS version of the mdout fixture")
    ap.add_argument("--readir", type=Path, help="GROMACS readir.cpp")
    ap.add_argument("--cpmd", type=Path, help="the CPMD source tree")
    ap.add_argument("--commit", default="master", help="the CPMD tree's commit, for locators")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.engine == "gromacs":
        if not args.readir:
            ap.error("gromacs needs --readir")
        catalog = gromacs_catalog(args.version, args.readir)
    else:
        if not args.cpmd:
            ap.error("cpmd needs --cpmd")
        catalog = cpmd_catalog(args.cpmd, args.commit)
    print(write(catalog, args.check))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
