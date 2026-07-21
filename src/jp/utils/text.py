"""
text.py

Text/ID-normalization toolkit for building the case/judge datasets from
raw CAP/CourtListener/opinion-text data: case-name and docket normalization,
judge-name extraction from opinion text, circuit inference, citation
parsing, and outcome/entity-type classification cleanup.

Only norm_id, _split_citation_string, and _is_case_citation are currently
imported by an active module (jp.pipeline.citation_embeddings); the rest
support the raw-data ingestion/classification pipeline that builds
appellate_cases.parquet, which lives outside scripts/ in this repo.
"""

import re
import ast
import hashlib
import numpy as np
import pandas as pd
import tiktoken
from pathlib import Path

from jp.utils.constants import circuits_to_district

def normalize_case_name(name: str) -> str:
    """
    Normalize a case caption for fuzzy matching.
    Steps:
      1. Lowercase
      2. Standardize/remove 'v.' / 'vs.' -> remove connector
      3. Drop punctuation
      4. Remove stopwords (case-insensitive)
    """

    _STOPWORDS = {
        "appellant","appellee","petitioner","respondent","defendant","plaintiff","appeal",
        "intervenor","movant","united","states","of","america","the","et","al","and","a","an",
        "as","ex","rel","for","its","etal","department","dept","district","commonwealth",
        "people","state","in","re","debtor","business","appellants","enterprise","hereafter",
        "hereinafter","successor","trustee","trustees","plaintiffs","defendants","partners",
        "partnership","partnerships","associates","association","associations","et. al","others",
        "incorporated","incorporated.", "in", "the", "matter", "of", "and", "of the",
}
    
    _REPLACEMENTS = {
    r"\bh/?w\b": "spouse",             # h/w → spouse
    r"\bhis wife\b": "spouse",
    r"\bhusband\b": "spouse",
    r"\bwife\b": "spouse",
    r"\bcompany\b": "corp",
    r"\bcorporation\b": "corp",
    r"\bco\b": "corp",
    r"\binc\.?\b": "corp",
    r"\bltd\.?\b": "corp",
    r"\bllc\.?\b": "corp",
    r"&": "and"
}
    
    if not isinstance(name, str) or not name.strip():
        return ""

    # lowercase
    x = name.lower()

    # standardize/remove "v.", "vs", "vs.", "v"
    x = re.sub(r"\b(vs?\.?)\b", " ", x)

    for pat, repl in _REPLACEMENTS.items():
        x = re.sub(pat, repl, x)
        
    # drop punctuation (anything not alphanumeric or whitespace)
    x = re.sub(r"[^\w\s]", " ", x)

    # split, drop stopwords, rejoin
    tokens = [t for t in x.split() if t and t not in _STOPWORDS]

    return " ".join(tokens)

def norm_id(x):
    """Normalize an ID to a string, stripping a spurious trailing '.0' left
    by float coercion."""
    if pd.isna(x): return None
    s = str(x).strip()
    # drop trailing ".0" from floats
    if s.endswith(".0"):
        try:
            return str(int(float(s)))
        except Exception:
            return s
    return s

def split_on_v(name: str):
    """
    Split caption into (left, right) around the **rightmost** legal connector.
    Avoids splitting on middle initials like 'Johnny V. Brown'.
    Returns (None, None) if no valid split. Outputs are lowercased & trimmed.
    """

    # Looks for any variation of v./vs./versus
    ############################################################################################################
    _V_CONN = re.compile(r"\s+(?:v(?:\.|s\.?)?|versus)\s+", re.IGNORECASE)

    if not isinstance(name, str) or not name.strip():
        return (None, None)

    s       = " ".join(name.strip().split())  # collapse weird whitespace
    last    = None
    
    # If there's a clear defendant and plaintiff side, split these groups. If not, keep them the same. 
    ############################################################################################################
    for m in _V_CONN.finditer(s):
        last = m
    if not last:
        return (None, None)

    left    = s[:last.start()].strip().lower()
    right   = s[last.end():].strip().lower()

    if left and right:
        return left, right
    return (None, None)

def split_normalize_dockets(s):
    """Split a raw docket-number string (e.g. "Nos. 12-345, 12-346") into a
    list of normalized, uppercased docket tokens."""
    if not isinstance(s, str) or not s.strip():
        return []
    x = re.sub(r"\b[Nn]os?\.\s*", "", s)
    parts = re.split(r"[,\;/\s]+", x)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        p = p.replace("–","-").replace("—","-")
        p = re.sub(r"[^A-Za-z0-9\-/\.]+", "", p)
        if p:
            out.append(p.upper())
    return out

def extract_all_dockets(text):
    """Find the first "No./Nos." block in opinion text and return its
    normalized docket tokens (via split_normalize_dockets)."""
    _DOCKET_PAT = re.compile(r"\b[Nn]os?\.\s*[A-Za-z0-9\-_/\. ,;]+")
    if not isinstance(text, str) or not text.strip():
        return []
    m = _DOCKET_PAT.search(text)  # first “No.”/“Nos.” block near the top
    if not m:
        return []
    return split_normalize_dockets(m.group(0))


def _candidate_judge_names(raw):
    """
    Extract plausible judge-name needles from opinion_author_raw.
    - split on ; , and 'and'
    - keep alphabetic tokens
    - drop titles + suffixes (Jr, Sr, II, III, IV, ...)
    - return last names and first+last combos
    """
    if not isinstance(raw, str) or not raw.strip():
        return []

    # normalize separators
    x              = re.sub(r"\band\b", ",", raw, flags=re.I)
    parts          = re.split(r"[;,\n]+", x)

    needles        = set()
    drop_titles    = {"judge","chief","circuit","district","magistrate","senior","acting","visiting","bankruptcy"}
    drop_suffixes  = {"jr","jr.","sr","sr.","ii","iii","iv","v"}

    # Roman numeral pattern
    roman_pat = re.compile(
        r"^(?=[MDCLXVI])M{0,4}(CM|CD|D?C{0,3})"
        r"(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$", re.I
    )

    for part in parts:
        toks        = [t for t in re.findall(r"[A-Za-z]+", part) if t]
        toks_lower  = [t.lower() for t in toks]

        # drop titles, suffixes, and roman numerals
        toks = [
            t for t, l in zip(toks, toks_lower)
            if l not in drop_titles and l not in drop_suffixes and not roman_pat.match(t)
        ]

        if not toks:
            continue

        # last-name candidate
        needles.add(toks[-1])

        # first+last combo
        if len(toks) >= 2:
            needles.add(f"{toks[0]} {toks[-1]}")

    return list(needles)

def _text_contains_any(hay: str, needles: list[str]) -> bool:
    """True if any needle appears in hay (whole-word for single tokens,
    substring for "first last" combos)."""
    if not isinstance(hay, str) or not hay.strip() or not needles:
        return False
    
    H = hay.lower()
    for n in needles:
        n = n.strip()
        if not n:
            continue
        # whole-word for single token; substring for two-token form
        if " " in n:
            if n.lower() in H:
                return True
        else:
            if re.search(rf"\b{re.escape(n.lower())}\b", H):
                return True
    return False

def _canon(s: str) -> str:
    """Lowercase and strip everything but letters, for loose string matching."""
    return re.sub(r"[^a-z]", "", str(s or "").lower())

def _infer_circuit(app_court_name: str) -> str | None:
    """
    Return a normalized circuit key (e.g., 'first','second','third','fourth',...,'dc','federal')
    from an appellate 'court name' string. Returns None if not identified.
    """
    s = _canon(app_court_name)
    # common signals
    for key in ["first","second","third","fourth","fifth","sixth","seventh","eighth","ninth","tenth","eleventh"]:
        if key in s and ("circuit" in s or "ctappeals" in s or "courtofappeals" in s):
            return key
    return None

def truncate_opinion(text, max_tokens= 6000) -> str:
    """Encode text with tiktoken and truncate to max_tokens, keeping the
    head and tail (so both the opening and the disposition survive)."""
    enc = tiktoken.get_encoding("o200k_base")
    text = "" if text is None else str(text)
    toks = enc.encode(text)
    if len(toks) > max_tokens:
        head = toks[:max_tokens]
        tail = toks[-max_tokens:]
        toks = head + tail
    return enc.decode(toks)

def text_builder(df, limit, mx_tk):
    """ 
    Function to call in dataset.
    
    :param df: original df.
    :param limit: how many cases to load.
    :param max_tokens_each: how many of the last tokens we want to keep.
    """
    # if limit    == None:
    #     subset  = df[df['is_appellate']==1].copy()
    # else:
    #     subset  = df[df['is_appellate']==1].head(limit).copy()
    if limit    == None:
        subset  = df.copy()
    else:
        subset  = df.head(limit).copy()
    
    results = []

    for _, row in subset.iterrows():
        cid         = row["unique_id"]
        raw_text    = row["opinion_text"]
        trimmed     = truncate_opinion(raw_text, max_tokens=mx_tk)
        results.append({"id": cid, "text": trimmed})

    return results

def ensure_dir(*parts) -> Path:
    """Create the directory at Path(*parts) if missing and return it."""
    path = Path(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path

def _norm_circuit(c) -> str:
    """
    Given a circuit name like '4th', '2nd', or '3d',
    return only the corresponding CourtListener code 'ca4', 'ca2', etc.
    Assumes user input is valid and properly formatted.
    """
    s = str(c).strip().lower()
    num = "".join(ch for ch in s if ch.isdigit())
    if not num:
        raise ValueError(f"Expected a numbered circuit like '4th' or '3d', got '{c}'")
    return f"ca{num}"

def norm_string(s):
    """Collapse whitespace and lowercase, for loose string comparisons."""
    return re.sub(r'\s+', ' ', str(s).strip().lower())

def _to_list(v):
    """Coerce a cell (already a list, NaN, JSON-ish string, or comma-separated
    string) into a plain Python list."""
    if isinstance(v, list): return v
    if pd.isna(v): return []
    if isinstance(v, str):
        s = v.strip()
        # if it looks like a JSON-ish list, parse it
        if (s.startswith('[') and s.endswith(']')) or (s.startswith('(') and s.endswith(')')):
            try: return list(ast.literal_eval(s))
            except: pass
        # else split on commas
        return [t.strip() for t in s.split(',') if t.strip()]
    return [str(v)]

def extract_state_from_district(court_name):
    """
    Example court_name:
    'United States District Court for the Eastern District of Pennsylvania'
    → 'Pennsylvania'
    """
    if not isinstance(court_name, str):
        return np.nan

    name = court_name.lower()

    for circ, d in circuits_to_district.items():
        for state in d["district"]:
            if state.lower() in name:
                return state
    return np.nan

def _split_citation_string(cited_str):
    """
    Split a raw citation string into individual citations.

    Heuristic:
      - Split on commas/semicolons.
      - A new citation starts when a piece begins with a digit
        AND we already have something in the buffer.
      - Otherwise, treat the piece as a continuation of the current citation.
    """
    if not isinstance(cited_str, str):
        return []

    # Trim whitespace and quotes
    cited_str = cited_str.strip().strip('"').strip("'")

    # Treat semicolons as separators too
    cited_str = cited_str.replace(";", ",")

    parts = [p.strip() for p in cited_str.split(",") if p.strip()]
    if not parts:
        return []

    citations = []
    current = ""

    for p in parts:
        if re.match(r"^\d", p) and current:
            # starts with digit and we already have a citation → start new
            citations.append(current)
            current = p
        else:
            # continuation of current citation
            if current:
                current = current + ", " + p
            else:
                current = p

    if current:
        citations.append(current)

    return citations

import re

def _is_case_citation(cite: str) -> bool:
    """
    Returns True if the citation string appears to be a judicial case citation.
    Returns False for statutes, codified laws, rules, regulations, treatises, etc.
    """
    if not isinstance(cite, str):
        return False

    s = cite.strip()

    # ---- DEFINITELY NOT CASE CITATIONS ----
    # Statutes
    if "U.S.C" in s or "§" in s or "Stat." in s:
        return False
    
    # Regulations
    if "C.F.R" in s or "Fed. Reg" in s:
        return False
    
    # Federal Rules (FRCP, FRE, etc.)
    if re.search(r"\bF\.R\.(E|C|A|P)\b", s):
        return False

    # Constitution
    if "Const." in s:
        return False

    # Law review / academic citations — optional filter
    if "L. Rev" in s or "Law Review" in s:
        return False

    # ---- CASE REPORTER PATTERNS (POSITIVE SIGNALS) ----

    # U.S. Reports
    if re.search(r"^\d+\s+U\.S\.\s+\d+", s):
        return True

    # Supreme Court reporter (S.Ct.)
    if re.search(r"^\d+\s+S\.Ct\.\s+\d+", s):
        return True

    # Federal Reporter (F., F.2d, F.3d)
    if re.search(r"^\d+\s+F\.\d*d\s+\d+", s):
        return True

    # Federal Supplement (district courts)
    if re.search(r"^\d+\s+F\.Supp\.?\d*\s+\d+", s):
        return True

    # Regional reporters (A., A.2d, N.E., N.W., So., P., etc.)
    if re.search(r"^\d+\s+[A-Z]\.?[23]d?\s+\d+", s):
        return True

    # Atlantic Reporter in verbose West form ("West's Atlantic Reporter, Second Series")
    if "West's Atlantic Reporter" in s:
        return True

    # U.S. App. D.C. (D.C. Circuit reporter)
    if re.search(r"U\.S\.App\. D\.C\.", s):
        return True

    # Daily Washington Law Reporter, etc.
    if re.search(r"Daily Wash\. L\. Rptr\.", s):
        return True

    # Generic rule: volume number + reporter-like words + page number
    if re.search(r"^\d+ .* \d+$", s):
        return True

    return False

def opinion_word_count(text):
    """Word count of an opinion's text, or NaN if not a string."""
    if not isinstance(text, str):
        return np.nan
    return len(text.split())

def _ensure_datetime_col(df, col):
    """Coerce df[col] to datetime in place, if col is present."""
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

def _ensure_numeric_col(df, col):
    """Coerce df[col] to numeric in place, if col is present."""
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def clean_entity_type(col: pd.Series) -> pd.Series:
    """
    Normalize raw plaintiff/defendant entity labels into:
    - government
    - corporation
    - individual
    - other

    Logic:
    - Any value containing 'government' → government
    - Any value containing 'company' or 'corporation' → corporation
    - Any value containing 'individual' or 'person' → individual
    - Everything else → other
    """

    s = (
        col.astype(str)
           .str.strip()
           .str.lower()
    )

    def map_type(x: str) -> str:
        if "government" in x:
            return "government"

        if ("company" in x) or ("corporation" in x) or ("corp" in x):
            return "corporation"

        if ("individual" in x) or ("person" in x):
            return "individual"

        if x in {"unknown", "nan", ""}:
            return "other"

        return "other"

    return s.apply(map_type)

def clean_outcome(col: pd.Series) -> pd.Series:
    """
    Normalize case outcomes into four buckets:
        - 'plaintiff'
        - 'defendant'
        - 'mixed'
        - 'procedural'

    Logic:
    - plaintiff_wins        → plaintiff
    - defendant_wins        → defendant
    - mixed_or_partial      → mixed
    - procedural_or_no_merits → procedural
    - other_or_unclear / NaN → mixed (conservative default)
    """

    s = (
        col.astype(str)
           .str.strip()
           .str.lower()
    )

    def map_outcome(x: str) -> str:
        if x == "plaintiff_wins":
            return "plaintiff"

        if x == "defendant_wins":
            return "defendant"

        if x == "procedural_or_no_merits":
            return "procedural"

        if x == "mixed_or_partial":
            return "mixed"

        if x in {"other_or_unclear", "nan", ""}:
            return "mixed"

        # Safety fallback
        return "mixed"

    return s.apply(map_outcome)

def clean_case_type(col):
    """
    Map hundreds of dispute types into broad case_type categories:
        civil, criminal, habeas, bankruptcy, other
    """

    s = col.astype(str).str.strip().str.lower()

    # Fix common typos
    fixes = {
        " contract": "contract",
        "insurance coverage": "insurance_coverage",
        "adminstrative_law": "administrative_law",
        "habeas_corps_related": "habeas_corpus_related",
        "habeas_corpetus": "habeas_corpus",
        "habeas_corpis": "habeas_corpus",
        "maritime lien": "maritime_lien",
        "maritime_lien": "maritime_lien",
        "largc_corporation": "large_corporation",
    }
    s = s.replace(fixes)

    # --- CATEGORY SETS ------------------------------------------------------

    criminal_types = {
        "criminal_related_motion",
        "habeas_or_criminal_motion",  # hybrid but treat as criminal/habeas
    }

    habeas_types = {
        "habeas_corpus",
        "habeas",
        "habeas_related",
        "habeas_corpus_related",
        "habeas_corps_related",
        "habeas_corpetus",
        "habeas_corpis",
    }

    bankruptcy_types = {
        "bankruptcy_related",
    }

    # CIVIL CATEGORIES — giant class
    civil_types = {
        "contract", "contracts",
        "tort_personal_injury", "tort_property_damage", "tort_fraud",
        "product", "product_liability",
        "product liability",
        "employment_labor", "labor",
        "property_real_estate",
        "administrative_law",
        "civil_rights",
        "constitutional_challenge",
        "tax",
        "environmental",
        "securities",
        "antitrust",
        "medical malpractice",
        "medical_malpractice",
        "medical_malpractice_and_contract",
        "insurance", "insurance_coverage", "insurance_claims", "insurance_related",
        "insurance_benefits", "insurance_dispute",
        "intellectual_property",
        "defamation", "libel", "libel_and_slander",
        "equitable",
        "unfair_competition",
        "eminent_domain",
        "agricultural",
        "corporate", "corporate_governance",
        "trust",
        "wrongful_death",
        "partnership",
        "disability", "disability_related", "disability_benefits",
        "social_security", "social_security_disability",
        "banking_related",
        "maritime", "maritime_lien", "admiralty",
        "injunction",
        "consumer_credit", "consumer_rights", "consumer_protection", "consumer_fraud",
        "campaign_finance",
        "probate",
        "professional malpractice", "professional_malpractice",
        "professional_negligence",
        "healthcare_related", "healthcare_benefits",
        "redistricting",
        "declaratory_judgment",
        "tortious_interference_with_contract",
        "tortious_interference",
        "tortious interference with contract",
        "false_claims_act", "False Claims Act",
        "fraudulent_conveyance", "fraud",
        "education_law", "education_related", "educational", "educational_law",
        "special_education", "education_for_handicapped_children",
        "juvenile_law",
        "housing",
        "advertising",
        "transportation",
        "customs_tariff",
        "class_action",
        "medical malpractice",
    }

    def mapper(x):
        if x in criminal_types:
            return "criminal"
        if x in habeas_types:
            return "habeas"
        if x in bankruptcy_types:
            return "bankruptcy"
        if x in civil_types:
            return "civil"
        if "habeas" in x:
            return "habeas"  # catch-all for messy habeas strings
        if x == "unknown" or x == "other" or pd.isna(x):
            return "other"
        return "other"

    return s.apply(mapper)

def assign_company_ruling(df):
    """
    Creates ruling indicator columns for BOTH company and government support.

    Expected cleaned inputs:
        - plaintiff_clean in {"government","corporation","individual","other"}
        - defendant_clean in {"government","corporation","individual","other"}
        - outcome_clean   in {"plaintiff","defendant","mixed","procedural"}

    Adds columns:
        - company_ruling:    {"company_favored","company_lost","no_company","ignore"}
        - government_ruling: {"government_favored","government_lost","no_government","ignore"}

    Backwards compatibility:
        - Also sets `ruling` = `company_ruling` (older code expects df["ruling"]).
    """

    # COMPANY rulings
    # -------------------------
    df["pl_company"]  = df["plaintiff_clean"] == "corporation"
    df["def_company"] = df["defendant_clean"] == "corporation"

    df.loc[~(df["pl_company"] | df["def_company"]), "company_ruling"] = "no_company"
    df.loc[df["outcome_clean"].isin(["mixed", "procedural"]), "company_ruling"] = "ignore"

    df.loc[(df["pl_company"])  & (df["outcome_clean"] == "plaintiff"), "company_ruling"] = "company_favored"
    df.loc[(df["def_company"]) & (df["outcome_clean"] == "defendant"), "company_ruling"] = "company_favored"

    df.loc[(df["pl_company"])  & (df["outcome_clean"] == "defendant"), "company_ruling"] = "company_lost"
    df.loc[(df["def_company"]) & (df["outcome_clean"] == "plaintiff"), "company_ruling"] = "company_lost"

    # GOVERNMENT rulings
    # -------------------------
    df["pl_gov"]  = df["plaintiff_clean"] == "government"
    df["def_gov"] = df["defendant_clean"] == "government"

    df.loc[~(df["pl_gov"] | df["def_gov"]), "government_ruling"] = "no_government"
    df.loc[df["outcome_clean"].isin(["mixed", "procedural"]), "government_ruling"] = "ignore"

    df.loc[(df["pl_gov"]) & (df["outcome_clean"] == "plaintiff"), "government_ruling"] = "government_favored"
    df.loc[(df["def_gov"]) & (df["outcome_clean"] == "defendant"), "government_ruling"] = "government_favored"

    df.loc[(df["pl_gov"]) & (df["outcome_clean"] == "defendant"), "government_ruling"] = "government_lost"
    df.loc[(df["def_gov"]) & (df["outcome_clean"] == "plaintiff"), "government_ruling"] = "government_lost"

    # Keep existing downstream code working
    df["ruling"] = df["company_ruling"]

    return df

def normalize_text(s: str) -> str:
    """Lowercase, strip, and collapse whitespace."""
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

def make_case_uid(row: pd.Series) -> str:
    """Hash court/docket/date/name/author into a stable case unique ID."""
    key = "|".join([
        normalize_text(row["court_name"]),
        normalize_text(row["docket_number"]),
        str(row["decision_date"].date() if pd.notna(row["decision_date"]) else ""),
        normalize_text(row["name"]),
        str(int(row["opinion_author_id"])) if pd.notna(row["opinion_author_id"]) else "",
    ])
    return hashlib.sha1(key.encode("utf-8")).hexdigest()
