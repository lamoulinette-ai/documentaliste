"""De quoi parle une question, et si une phrase ou un extrait en parle aussi."""

from __future__ import annotations

from documentaliste.probes.lexical import normaliser

#: Nombre de termes de la question, les plus rares du corpus, qui en désignent le sujet.
TERMES_DU_SUJET = 3

#: Termes du sujet que l'extrait doit porter.
TERMES_EXIGES = 2

#: Longueur du préfixe sur lequel deux formes d'un même mot sont rapprochées.
PREFIXE = 6

#: Rareté à partir de laquelle un terme désigne un produit, une maladie ou un acte.
RARETE_DISTINCTIVE = 7.0

#: Mots courants des questions, qui n'en désignent jamais le sujet.
_COURANTS = frozenset(
    """
    ans aujourd hui chez comment contre doit doivent entre existe faut font fait moins patient
    patientes patients peut peuvent personne personnes place plus recommande recommandee
    recommandees recommandes sans selon soit
    """.split()
)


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


def termes_greffes(
    affirmation: str, extrait: str, question: str, raretes: dict[str, float]
) -> list[str]:
    """Termes distinctifs de la question que l'affirmation reprend et que l'extrait ignore."""
    affirmes = {t[:PREFIXE] for t in normaliser(affirmation)}
    presents = {t[:PREFIXE] for t in normaliser(extrait)}
    return [
        terme
        for terme in dict.fromkeys(normaliser(question))
        if len(terme) > 2
        and terme not in _COURANTS
        and raretes.get(terme, float("inf")) >= RARETE_DISTINCTIVE
        and terme[:PREFIXE] in affirmes
        and terme[:PREFIXE] not in presents
    ]
