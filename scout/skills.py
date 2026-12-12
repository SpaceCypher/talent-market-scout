"""Reviewed skill alias table. Exact matches only after case/space normalization; C, C++, C#, Java, JavaScript stay distinct."""
from __future__ import annotations

import re

ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ts": "TypeScript", "typescript": "TypeScript",
    "py": "Python", "python": "Python", "python3": "Python",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "tableau": "Tableau",
    "sql": "SQL", "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server", "sql server": "SQL Server",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP", "azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes", "docker": "Docker",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js", "react": "React", "reactjs": "React", "react.js": "React",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "c": "C", "c++": "C++", "cpp": "C++", "c#": "C#", "csharp": "C#", "java": "Java",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "matlab": "MATLAB", "r": "R",
}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# An amount with a money cue: currency symbol/code, Indian units, k-suffix or an explicit pay period.
MONEY = re.compile(r"(?:[$₹£€]|\b(?:usd|inr|gbp|eur|rs\.?)\s*)\s*\d|\d[\d,.]*\s*(?:k\b|lpa\b|lakhs?\b|crores?\b|"
                   r"(?:per|/|an?)\s*(?:year|yr|annum|month|mo|hour|hr)\b)", re.I)


def is_pay_quote(text: str) -> bool:
    return bool(MONEY.search(text))


def quote_in(span: str | None, text: str) -> bool:
    """A real verbatim quote: at least 3 visible characters and present in the text after whitespace/case folding."""
    s = norm(span or "")
    return len(s) >= 3 and s in norm(text)


def canonical(skill: str) -> str:
    key = norm(skill).rstrip(".,;:")
    return ALIASES.get(key, skill.strip().rstrip(".,;:"))  # unknown skills are grouped case-insensitively downstream


def mentioned(skill: str, text: str) -> bool:
    """True if `skill` (or any alias of its canonical form) appears in `text` as a whole token."""
    target = canonical(skill)
    names = {norm(skill), norm(target)} | {k for k, v in ALIASES.items() if v == target}
    hay = norm(text)
    return any(re.search(r"(?<![\w+#])" + re.escape(n) + r"(?![\w+#])", hay) for n in names if n)
