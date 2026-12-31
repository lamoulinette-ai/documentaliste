"""Le constat d'absence n'est gardé que prouvé par l'extrait cité."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from documentaliste.probes.absence import (
    admet_le_silence,
    controler,
    enonce_une_absence,
    parle_des_extraits,
)
from documentaliste.probes.reponse import Affirmation, Reponse
from documentaliste.probes.sujet import porte_sur_le_sujet

QUESTION = "Quelle place pour la cryothérapie corps entier dans la polyarthrite rhumatoïde ?"
RARETES = {
    "cryotherapie": 9.0,
    "polyarthrite": 7.0,
    "rhumatoide": 7.5,
    "corps": 3.0,
    "entier": 4.0,
}


def _controler(
    texte: str, extrait: str, nature: str = "constat_absence", numero: int = 1, motif: str = ""
):
    reponse = Reponse(QUESTION, motif, (Affirmation(texte, numero),), nature)
    return controler(reponse, [SimpleNamespace(texte=extrait)], RARETES)


class TestVerdict:
    def test_un_constat_prouve_est_garde(self) -> None:
        rendue = _controler(
            "Il n'existe pas de données sur la cryothérapie dans la polyarthrite rhumatoïde.",
            "Cryothérapie corps entier et polyarthrite rhumatoïde : aucune étude disponible.",
        )
        assert rendue.issue == "constat_absence"

    def test_une_absence_sur_une_autre_maladie_devient_un_refus(self) -> None:
        rendue = _controler(
            "Il n'existe pas de données sur la cryothérapie.",
            "Cryothérapie corps entier et fibromyalgie : aucune étude disponible.",
        )
        assert rendue.issue == "refus"

    def test_une_absence_que_l_extrait_n_enonce_pas_devient_un_refus(self) -> None:
        rendue = _controler(
            "Il n'existe pas de données établies.",
            "Cryothérapie, polyarthrite rhumatoïde, spondylarthrite, arthrose.",
        )
        assert rendue.issue == "refus"

    def test_le_modele_qui_decrit_ses_extraits_a_refuse(self) -> None:
        rendue = _controler(
            "Les extraits ne décrivent pas la place de la cryothérapie.",
            "Cryothérapie corps entier et polyarthrite rhumatoïde : aucune étude disponible.",
        )
        assert rendue.issue == "refus"

    def test_le_modele_qui_admet_le_silence_ne_constate_rien(self) -> None:
        rendue = _controler(
            "Il n'existe pas de données sur la cryothérapie dans la polyarthrite rhumatoïde.",
            "Cryothérapie corps entier et polyarthrite rhumatoïde : aucune étude disponible.",
            motif="Aucun extrait ne mentionne la place de la cryothérapie.",
        )
        assert rendue.issue == "refus"

    def test_une_absence_hors_sujet_dans_l_affirmation_est_retiree(self) -> None:
        rendue = _controler(
            "Aucune donnée sur le statut de risque n'est disponible.",
            "Cryothérapie corps entier et polyarthrite rhumatoïde : aucune étude disponible.",
        )
        assert rendue.issue == "refus"

    def test_un_contenu_etiquete_absence_redevient_une_reponse(self) -> None:
        rendue = _controler("La séance dure trois minutes.", "La séance dure trois minutes.")
        assert rendue.issue == "reponse" and len(rendue.affirmations) == 1

    def test_un_extrait_inexistant_ne_prouve_rien(self) -> None:
        rendue = _controler("Il n'existe pas de données.", "aucune étude", numero=7)
        assert rendue.issue == "refus"

    def test_une_reponse_ordinaire_n_est_pas_touchee(self) -> None:
        rendue = _controler("Les extraits indiquent trois minutes.", "x", nature="reponse")
        assert rendue.issue == "reponse"


@pytest.mark.parametrize(
    "texte",
    [
        "Il n'existe pas de données sur ce point.",
        "Il n’y avait pas, en 2005, de donnée permettant de privilégier une classe.",
        "La littérature ne permet pas de conclure.",
        "Il n’est pas possible de conclure sur l’impact de la voie d’abord.",
        "Les techniques n’ont jamais été comparées au regard du risque.",
        "Aucun critère de diagnostic précis n'a été établi.",
        "Le groupe de travail relève le besoin d’études.",
        "Les données disponibles sont particulièrement rares.",
    ],
)
def test_les_tournures_d_absence_sont_reconnues(texte: str) -> None:
    assert enonce_une_absence(texte)


@pytest.mark.parametrize(
    "texte",
    [
        "Les mastocytoses indolentes représentent 87 % des cas.",
        "Le traitement n'est pas recommandé chez l'enfant.",
        "L'absence de fièvre n'exclut pas le diagnostic.",
    ],
)
def test_une_phrase_ordinaire_n_est_pas_une_absence(texte: str) -> None:
    assert not enonce_une_absence(texte)


def test_les_extraits_designes_par_le_modele() -> None:
    assert parle_des_extraits("Les extraits ne mentionnent pas ce médicament.")
    assert not parle_des_extraits("La HAS ne mentionne pas ce médicament.")


def test_le_sujet_tolere_les_flexions() -> None:
    assert porte_sur_le_sujet("Polyarthrites rhumatoïdes sévères.", QUESTION, RARETES)


@pytest.mark.parametrize(
    ("motif", "attendu"),
    [
        ("Aucun extrait ne mentionne ce traitement.", True),
        ("Les extraits ne précisent pas le délai.", True),
        ("Aucune donnée n'est rapportée dans les extraits.", True),
        ("Aucune donnée ne permet de comparer les deux examens.", False),
        ("Aucun extrait ne démontre une supériorité claire.", False),
        ("", False),
    ],
)
def test_le_motif_qui_admet_le_silence(motif: str, attendu: bool) -> None:
    assert admet_le_silence(motif) is attendu
