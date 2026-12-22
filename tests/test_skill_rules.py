"""The skill rules, and the federated-marketplace referral they ship beside.

A skill's description is carried in every session whether or not it fires, so
these rules are the only place a vague one gets caught before it becomes a
permanent cost to every user. The tests below pin both halves of that: what
blocks publication, and what is merely reported so a reviewer can judge it.
"""

from __future__ import annotations

from pathlib import Path


from clio_kit.community import (
    read_community_entries,
    read_federated_marketplaces,
)
from clio_kit.skills import (
    check_skill,
    check_skill_collection,
)

GOOD_DESCRIPTION = (
    "Use when a diffraction pattern needs indexing or a lattice parameter "
    'refined. Triggers on "index this pattern", "refine the lattice". '
    "Not for electron microscopy imaging; use an imaging skill."
)


def write_skill(
    root: Path,
    name: str,
    *,
    description: str = GOOD_DESCRIPTION,
    evals: bool = True,
    extra: str = "",
) -> Path:
    """Write one skill directory and return it."""
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n{extra}---\n\n# {name}\n",
        encoding="utf-8",
    )
    if evals:
        (skill_dir / "evals.md").write_text("# Evals\n\n## S1\n", encoding="utf-8")
    return skill_dir


def test_a_well_formed_skill_raises_nothing(tmp_path: Path) -> None:
    report = check_skill(write_skill(tmp_path, "reading-diffraction-patterns"))
    assert report.problems == []
    assert report.advisories == []
    assert report.ok


def test_a_skill_without_recorded_scenarios_is_blocked(tmp_path: Path) -> None:
    """Untested by definition, which is the whole reason evals are required."""
    report = check_skill(write_skill(tmp_path, "untested-skill", evals=False))
    assert not report.ok
    assert any("eval scenarios" in problem for problem in report.problems)


def test_our_own_skills_all_satisfy_the_rules_we_publish() -> None:
    """The bar we ask outside contributors to clear is the bar we clear."""
    skills_root = Path(__file__).resolve().parent.parent / "skills"
    reports = [
        report
        for collection in sorted(skills_root.iterdir())
        if collection.is_dir()
        for report in check_skill_collection(collection / "skills")
    ]
    assert reports, "expected to find shipped skills"
    failing = {report.name: report.problems for report in reports if report.problems}
    assert not failing, f"shipped skills violate our own rules: {failing}"


# --- federated marketplaces ------------------------------------------------


# --- live vs baked federated catalogue --------------------------------------
#
# A referral baked into the wheel only reaches users on a clio-kit release,
# which defeats the point of indexing: a contributor's catalogue should arrive
# on the next `marketplace update`. So the live copy inside the marketplace
# wins, and the baked snapshot is only a fallback.


def test_our_own_skills_all_pass_the_maintained_rules() -> None:
    """Maintained means a `clio-` package; other folders follow the open rules.

    `clio-kit skill validate --maintained <skill>` reports the same problems.
    """
    root = Path(__file__).resolve().parents[1]
    skills = [
        path.parent
        for kind in ("skills", "plugins", "agents", "hooks")
        for path in (root / kind).glob("clio-*/skills/*/SKILL.md")
    ]
    assert skills
    for skill in skills:
        assert check_skill(skill, maintained=True).problems == []


# --- the entries actually committed here -----------------------------------
#
# Every test above builds its own entry in a tmp_path, so all of them pass on a
# repository whose real entries are malformed. An outside contribution is a
# pull request that adds one file under community/entries/ and touches nothing
# else, which is exactly the shape no other check sees.


def test_the_committed_community_entries_parse() -> None:
    """The real entries, not a fixture: this is what a contribution changes."""
    repo_root = Path(__file__).resolve().parents[1]
    entries = read_community_entries(repo_root)
    federated = read_federated_marketplaces(repo_root)

    # Reading them at all is the assertion -- both readers raise ValueError on
    # a malformed entry. That every entry lands in exactly one of the two lists
    # is what keeps a referral from being published as an installable plugin.
    # With no entries committed, the readers still have to succeed on the empty set.
    names = [entry["name"] for entry in entries] + [f["name"] for f in federated]
    assert len(names) == len(set(names))
    for referral in federated:
        assert referral["add_command"].startswith("claude plugin marketplace add ")
