"""Contrôle mécanique du constat d'absence, sans appel au modèle.

Un constat d'absence n'est retenu que si l'affirmation l'énonce, si l'extrait cité l'énonce
aussi, et si cet extrait porte sur le sujet de la question.
"""

from __future__ import annotations

import re
from dataclasses import replace

from documentaliste.probes.sujet import nomme_le_sujet, porte_sur_le_sujet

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


def _extrait_cite(affirmation, passages: list) -> str:  # noqa: ANN001
    """Texte de l'extrait cité, vide quand il ne fait pas partie de ceux fournis."""
    if not 1 <= affirmation.extrait <= len(passages):
        return ""
    return passages[affirmation.extrait - 1].texte


def controler(reponse, passages: list, raretes: dict[str, float]):  # noqa: ANN001, ANN201
    """Réponse dont le constat d'absence est prouvé, requalifié ou retiré.

    Sans affirmation d'absence, le constat devient une réponse ordinaire. Une affirmation
    d'absence que son extrait ne prouve pas est retirée. Quand le modèle admet le silence des
    extraits, l'issue est un refus. De même sans affirmation restante.
    """
    if reponse.nature != "constat_absence":
        return reponse

    if admet_le_silence(reponse.refus):
        return replace(reponse, affirmations=(), nature="refus")

    question = reponse.question
    gardees = []
    constate = False
    for affirmation in reponse.affirmations:
        if parle_des_extraits(affirmation.texte):
            continue
        extrait = _extrait_cite(affirmation, passages)
        if not enonce_une_absence(affirmation.texte):
            gardees.append(affirmation)
        elif (
            enonce_une_absence(extrait)
            and porte_sur_le_sujet(extrait, question, raretes)
            and nomme_le_sujet(affirmation.texte, question, raretes)
        ):
            gardees.append(affirmation)
            constate = True
    nature = "constat_absence" if constate else "reponse" if gardees else "refus"
    return replace(reponse, affirmations=tuple(gardees), nature=nature)
