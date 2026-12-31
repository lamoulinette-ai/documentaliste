"""Une phrase ne peut pas nommer un sujet que son extrait ignore."""

from __future__ import annotations

from types import SimpleNamespace

from documentaliste.probes.controle import retirer_les_fautives, verifier
from documentaliste.probes.reponse import Affirmation, Reponse
from documentaliste.probes.sujet import termes_greffes

QUESTION = "Combien de temps surveiller un patient après l'injection de SonoVue ?"
RARETES = {"sonovue": 7.3, "surveiller": 5.7, "injection": 4.0, "temps": 3.0, "apres": 2.0}
SYPHILIS = "Surveiller les patients pendant 30 minutes après l'injection de pénicilline."


def test_un_produit_absent_de_l_extrait_est_greffe() -> None:
    phrase = "Surveiller 30 minutes après l'injection de SonoVue."
    assert termes_greffes(phrase, SYPHILIS, QUESTION, RARETES) == ["sonovue"]


def test_un_mot_courant_absent_de_l_extrait_est_tolere() -> None:
    phrase = "Il faut surveiller le patient 30 minutes après le SonoVue."
    extrait = "SonoVue : effets graves dans les 30 minutes."
    assert termes_greffes(phrase, extrait, QUESTION, RARETES) == []


def test_un_terme_que_la_phrase_ne_reprend_pas_n_est_pas_greffe() -> None:
    assert termes_greffes("Surveiller 30 minutes.", SYPHILIS, QUESTION, RARETES) == []


def test_un_terme_inconnu_du_corpus_est_distinctif() -> None:
    question = "Quelle place pour le zorblax ?"
    assert termes_greffes("Le zorblax est utile.", "Rien.", question, {}) == ["zorblax"]


def test_l_affirmation_greffee_est_signalee_et_retiree() -> None:
    fautive = Affirmation("Surveiller 30 minutes après l'injection de SonoVue.", 1)
    juste = Affirmation("Les effets graves du SonoVue surviennent dans les 30 minutes.", 2)
    reponse = Reponse(QUESTION, "", (fautive, juste), "reponse")
    passages = [
        SimpleNamespace(texte=SYPHILIS),
        SimpleNamespace(texte="SonoVue : effets graves dans les 30 minutes."),
    ]
    defauts = verifier(reponse, passages, RARETES)
    assert [d.affirmation for d in defauts] == [fautive.texte]
    assert defauts[0].motif.endswith("ne parle pas de « sonovue »")
    assert retirer_les_fautives(reponse, passages, RARETES).affirmations == (juste,)


def test_sans_raretes_le_sujet_n_est_pas_controle() -> None:
    reponse = Reponse(QUESTION, "", (Affirmation("Après le SonoVue, 30 minutes.", 1),), "reponse")
    assert verifier(reponse, [SimpleNamespace(texte=SYPHILIS)]) == []


def test_une_quantite_ecrite_autrement_dans_l_extrait_est_toleree() -> None:
    for phrase, extrait in (
        ("Rémission à 24 mois.", "Rémission à 24, 36 ou 60 mois."),
        ("Traitement pendant 14 jours.", "400 mg/j pour 14 j."),
        ("Entre 7 et 9 semaines d'aménorrhée.", "Entre 7 et 9 SA."),
        ("Mesure après 5 jours.", "Mesure après 5\n  jours."),
    ):
        reponse = Reponse("q", "", (Affirmation(phrase, 1),), "reponse")
        assert verifier(reponse, [SimpleNamespace(texte=extrait)]) == []


def test_une_quantite_inventee_reste_fautive() -> None:
    reponse = Reponse("q", "", (Affirmation("Débuter à 850 mg.", 1),), "reponse")
    assert verifier(reponse, [SimpleNamespace(texte="Débuter à 500 mg, 1 850 patients.")])
