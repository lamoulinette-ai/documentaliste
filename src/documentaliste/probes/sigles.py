"""Un sigle développé dans une phrase l'est-il comme dans le document cité ?"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from difflib import SequenceMatcher

#: Ressemblance à partir de laquelle deux mots sont la même forme, coquilles comprises.
RESSEMBLANCE = 0.85

#: Lettres qu'un sigle doit compter pour être lu dans un lexique, forme longue à sa suite.
LETTRES_LEXIQUE = 3

#: Mots de liaison, que l'on saute en remontant les initiales d'un sigle.
_LIAISONS = frozenset("a au aux d de des du en et l la le les ou par pour sur".split())

_DEVELOPPE = re.compile(r"([^().;:\[\]]{3,140})\(\s*([A-Z][A-Za-z0-9-]*[A-Z][A-Za-z0-9-]*)\s*\)")
_ESPACES = re.compile(r"\s+")
_MOT = re.compile(r"[a-z0-9]+")


def _mots(texte: str) -> list[str]:
    """Mots du texte, liaisons comprises, en minuscules et sans accents."""
    plie = unicodedata.normalize("NFD", texte.lower())
    return _MOT.findall("".join(c for c in plie if unicodedata.category(c) != "Mn"))


def developpements(texte: str) -> list[tuple[str, str]]:
    """Couples `(sigle, texte qui le précède)` pour chaque sigle entre parenthèses."""
    return [
        (sigle, avant.strip())
        for avant, sigle in _DEVELOPPE.findall(_ESPACES.sub(" ", texte))
        if any(mot not in _LIAISONS for mot in _mots(avant))
    ]


def _epeler(mots: list[str], lettres: list[str]) -> tuple[tuple[str, ...], int]:
    """Premiers mots dont les initiales sont ces lettres, et nombre de liaisons sautées."""
    retenus: list[str] = []
    liaisons = 0
    rang = 0
    for lettre in lettres:
        while rang < len(mots) and mots[rang] in _LIAISONS and mots[rang][0] != lettre:
            liaisons += bool(retenus)
            rang += 1
        if rang == len(mots) or mots[rang][0] != lettre:
            return (), 0
        retenus.append(mots[rang])
        rang += 1
    return tuple(retenus), liaisons


def _lettres(sigle: str) -> list[str]:
    return [c for c in sigle.lower() if c.isalpha()]


def definitions(textes: Iterable[str], sigle: str) -> set[tuple[str, ...]]:
    """Formes longues françaises que ces textes donnent au sigle, avant ou après lui.

    Une forme sans aucun mot de liaison n'est pas retenue : c'est le plus souvent la forme
    anglaise du sigle, que la phrase a le droit de traduire.
    """
    lettres = _lettres(sigle)
    trouvees = []
    for texte in textes:
        for trouve, avant in developpements(texte):
            if trouve == sigle:
                trouvees.append(_epeler(_mots(avant)[::-1], lettres[::-1]))
        if len(lettres) >= LETTRES_LEXIQUE:
            for suite in re.findall(rf"\b{re.escape(sigle)}\b(.{{3,140}})", texte):
                trouvees.append(_epeler(_mots(suite), lettres))
    return {forme for forme, liaisons in trouvees if liaisons}


def _proches(un: str, autre: str) -> bool:
    return SequenceMatcher(None, un, autre).ratio() >= RESSEMBLANCE


def mal_developpe(sigle: str, avant: str, formes: set[tuple[str, ...]]) -> bool:
    """Vrai si la phrase développe le sigle autrement que le document qu'elle cite.

    Sans verdict quand le document ne le définit pas, quand la phrase épelle elle-même le
    sigle, ou quand elle le fait précéder d'un autre sigle.
    """
    mots = _mots(avant)
    if not formes or avant.split()[-1].isupper():
        return False
    if _epeler(mots[::-1], _lettres(sigle)[::-1])[0]:
        return False
    dernier = next(mot for mot in reversed(mots) if mot not in _LIAISONS)
    return not any(
        any(_proches(dernier, mot) for mot in forme) or set(forme) <= set(mots) for forme in formes
    )
