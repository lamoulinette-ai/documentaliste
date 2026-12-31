"""Contrôle mécanique du constat d'absence, sans appel au modèle.

Un constat d'absence n'est retenu que si l'affirmation l'énonce, si l'extrait cité l'énonce
aussi, et si cet extrait porte sur le sujet de la question.
"""

from __future__ import annotations

import re
from dataclasses import replace

from documentaliste.probes.lexical import normaliser

#: Nombre de termes de la question, les plus rares du corpus, qui en désignent le sujet.
TERMES_DU_SUJET = 3

#: Termes du sujet que l'extrait doit porter.
TERMES_EXIGES = 2

#: Longueur du préfixe sur lequel deux formes d'un même mot sont rapprochées.
PREFIXE = 6

#: Mots courants des questions, qui n'en désignent jamais le sujet.
_COURANTS = frozenset(
    """
    ans aujourd hui chez comment contre doit doivent entre existe faut font fait moins patient
    patientes patients peut peuvent personne personnes place plus recommande recommandee
    recommandees recommandes sans selon soit
    """.split()
)

_OBJETS = (
    r"(?:donn[ée]e|[ée]tude|essai|recommandation|consensus|preuve|[ée]vidence|crit[èe]re|"
    r"m[ée]thode|publication|r[ée]f[ée]rence|litt[ée]rature|examen)s?"
)

#: Tournures par lesquelles un texte énonce qu'aucune réponse n'est établie.
_ABSENCE = re.compile(
    rf"\b(?:absence|manque|insuffisance|raret[ée])s? (?:de |d['’]|des )(?:\w+ )?{_OBJETS}"
    rf"|\baucune? (?:\w+ )?{_OBJETS}"
    rf"|\bpas (?:\w+ )?(?:de |d['’]){_OBJETS}"
    rf"|\bpas,? [^.;]{{0,20}}de {_OBJETS}"
    rf"|\bpeu (?:de |d['’]){_OBJETS}"
    rf"|{_OBJETS} [^.;]{{0,200}}(?:insuffisante?s?|rares?|limit[ée]e?s?|manquante?s?)"
    r"|\bne permet(?:tent|tant)? (?:pas|ni)"
    r"|\bpas possible de (?:conclure|r[ée]pondre|recommander|d[ée]finir|d[ée]terminer)"
    r"|\bjamais [ée]t[ée] (?:\w+ )?(?:compar|[ée]valu|[ée]tudi|d[ée]montr)[ée]\w*"
    r"|\b(?:n['’]a|n['’]ont) pas [ée]t[ée] (?:\w+ )?"
    r"(?:compar|[ée]valu|[ée]tudi|d[ée]montr|[ée]tabli|d[ée]termin)\w*"
    r"|\bbesoins? d['’][ée]tudes?"
    r"|\bincertitudes?\b"
    r"|\bpas rapport[ée] de\b",
    re.IGNORECASE,
)

#: Tournures par lesquelles le modèle décrit ce qu'on lui a fourni au lieu de citer la source.
_PARLE_DES_EXTRAITS = re.compile(
    r"\b(?:les|des|ces|aucun(?: des)?) (?:extraits?|passages?)\b"
    r"|\b(?:extraits?|passages?|documents?) fournis\b",
    re.IGNORECASE,
)

#: Tournures par lesquelles le motif du modèle admet que les extraits ignorent la question.
_EXTRAITS_MUETS = re.compile(
    r"\b(?:aucun|les|ces) extraits?\b[^.;]{0,40}?\bne?\b ?(?:l['’])?"
    r"(?:mentionn|trait|pr[ée]cis|abord|r[ée]pond|port|concern)\w*"
    r"|\b(?:dans les|issue?s? des) extraits\b",
    re.IGNORECASE,
)

_ESPACES = re.compile(r"\s+")


def enonce_une_absence(texte: str) -> bool:
    """Vrai si le texte écrit qu'une donnée, une preuve ou une conclusion manque."""
    return _ABSENCE.search(_ESPACES.sub(" ", texte)) is not None


def parle_des_extraits(texte: str) -> bool:
    """Vrai si la phrase décrit les extraits fournis et non ce qu'écrit la source."""
    return _PARLE_DES_EXTRAITS.search(texte) is not None


def admet_le_silence(motif: str) -> bool:
    """Vrai si le motif du modèle dit que les extraits n'abordent pas la question."""
    return _EXTRAITS_MUETS.search(motif) is not None


def sujet(question: str, raretes: dict[str, float]) -> list[str]:
    """Termes les plus rares de la question ; un terme inconnu du corpus vient en tête."""
    termes = [t for t in dict.fromkeys(normaliser(question)) if len(t) > 2 and t not in _COURANTS]
    termes.sort(key=lambda t: -raretes.get(t, float("inf")))
    return termes[:TERMES_DU_SUJET]


def porte_sur_le_sujet(extrait: str, question: str, raretes: dict[str, float]) -> bool:
    """Vrai si l'extrait contient assez de termes désignant le sujet de la question."""
    attendus = {t[:PREFIXE] for t in sujet(question, raretes)}
    presents = {t[:PREFIXE] for t in normaliser(extrait)}
    return len(attendus & presents) >= min(TERMES_EXIGES, len(attendus))


def nomme_le_sujet(affirmation: str, question: str, raretes: dict[str, float]) -> bool:
    """Vrai si l'affirmation reprend au moins un terme désignant le sujet de la question."""
    attendus = {t[:PREFIXE] for t in sujet(question, raretes)}
    return bool(attendus & {t[:PREFIXE] for t in normaliser(affirmation)})


def _extrait_cite(affirmation, passages: list) -> str:  # noqa: ANN001
    """Texte de l'extrait cité, vide quand il ne fait pas partie de ceux fournis."""
    if not 1 <= affirmation.extrait <= len(passages):
        return ""
    return passages[affirmation.extrait - 1].texte


def controler(reponse, passages: list, raretes: dict[str, float]):  # noqa: ANN001, ANN201
    """Réponse dont le constat d'absence est prouvé, requalifié ou retiré.

    Sans affirmation d'absence, le constat devient une réponse ordinaire. Une affirmation
    d'absence que son extrait ne prouve pas est retirée. Quand le modèle admet le silence des
    extraits, aucune absence n'est retenue et le reste doit porter sur le sujet. Sans
    affirmation restante, l'issue est un refus.
    """
    if reponse.nature != "constat_absence":
        return reponse

    question = reponse.question
    muets = admet_le_silence(reponse.refus)
    gardees = []
    constate = False
    for affirmation in reponse.affirmations:
        if parle_des_extraits(affirmation.texte):
            continue
        extrait = _extrait_cite(affirmation, passages)
        a_propos = porte_sur_le_sujet(extrait, question, raretes)
        if not enonce_une_absence(affirmation.texte):
            if a_propos or not muets:
                gardees.append(affirmation)
        elif (
            not muets
            and a_propos
            and enonce_une_absence(extrait)
            and nomme_le_sujet(affirmation.texte, question, raretes)
        ):
            gardees.append(affirmation)
            constate = True
    nature = "constat_absence" if constate else "reponse" if gardees else "refus"
    return replace(reponse, affirmations=tuple(gardees), nature=nature)
