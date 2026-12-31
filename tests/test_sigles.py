"""Un sigle développé dans une phrase doit l'être comme dans le document cité."""

from __future__ import annotations

import pytest

from documentaliste.probes.sigles import definitions, developpements, mal_developpe

THORAX = "Indications de la radiographie du thorax (RT)."
PALLIATIFS = "Sigles. EMSP : équipe mobile de soins palliatifs. HAD : hospitalisation à domicile."


def _verdict(phrase: str, document: str) -> bool:
    ((sigle, avant),) = developpements(phrase)
    return mal_developpe(sigle, avant, definitions([document], sigle))


@pytest.mark.parametrize(
    ("phrase", "document"),
    [
        ("La radiothérapie (RT) est réalisée.", THORAX),
        ("Collaborer avec les équipes mobiles de santé mentale (EMSP).", PALLIATIFS),
    ],
)
def test_un_autre_sens_que_celui_du_document_est_signale(phrase: str, document: str) -> None:
    assert _verdict(phrase, document)


@pytest.mark.parametrize(
    ("phrase", "document"),
    [
        ("La radiographie du thorax (RT) est réalisée.", THORAX),
        ("La radiothérapie (RT) est réalisée.", "La RT est réalisée."),
        (
            "La fraction expirée du monoxyde d'azote (FeNO).",
            "Fractional exhaled nitric oxide (FeNO).",
        ),
        ("La mastocytose systémique (MS).", "Les formes de mastocytose sytémique (MS)."),
        (
            "Les pneumonies aiguës communautaires (PAC).",
            "Les pneumonies acquises en communauté (PAC).",
        ),
        (
            "La mesure ambulatoire de la PA (MAPA).",
            "La mesure ambulatoire de la pression artérielle (MAPA).",
        ),
    ],
)
def test_un_sens_compatible_ou_inconnu_est_tolere(phrase: str, document: str) -> None:
    assert not _verdict(phrase, document)


def test_une_parenthese_ordinaire_n_est_pas_un_sigle() -> None:
    assert developpements("Le traitement (voir page 4) dure 10 jours (grade A).") == []
