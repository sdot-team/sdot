"""The page of the fourth round: the width rule at scale, the schema against sdot at 1e4. Numbers of the runs on lmo, 2026-12-18
( `library.py` ), copied here."""

from report import ROOT, Page

pg = Page( ROOT / "rapports/matrice-etalee-4.view", "À 1e4 graines, contre sdot" )
pg.brief( "<b>À 1e4 graines, le schéma converge là où sdot échoue</b> : sur la cible mixte et sur les pixels en amas, sdot stagne ou s'arrête à 600 itérations sur les 2 tirages ; le schéma converge en 57 à 126 matrices, 1 à 2 minutes sur lmo. La cible mixte passe aussi à 3e4 ( 79 à 102 ).<br>"
          "<b>Mais là où sdot marche, il est meilleur</b> : bosses, 56–59 matrices et 10 s contre 114–132 et 50–66 s. Sur les filaments, moitié moins de matrices que sdot, mais le même temps.<br>"
          "<b>Ma piste d'hier soir était fausse</b> : la règle de largeur n'explique pas les échecs à 3e4–1e5 ; aucun réglage ne les change. Rien n'est commité ; 1e5 n'est pas mesuré depuis les corrections." )
pg.fold( "Rappel : le schéma", "<p>Direction \\(d = M_\\sigma^{-1}(\\nu - a)\\) : \\(a\\) de la densité <b>exacte</b>, \\(M_\\sigma\\) de la densité floutée de \\(\\sigma\\) + plancher 1 %, plus le laplacien de Voronoï sur les murs des cellules écrasées. "
         "Pas accepté quand la pente du dual a perdu la moitié. Largeur : max des déplacements de murs demandés, oubliés de moitié à chaque itération. Une cellule disparue est relevée jusqu'à retoucher le support. "
         "Option <code>Tuning( spread_matrix = True )</code>, CPU, 2D, image de degré 0.</p>", key = "schema" )

pg.h2( "Une erreur de mesure, d'abord" )
pg.p( "Les premières séries sur lmo comparaient sdot à lui-même : gcc évaluait à faux le test de type <code>requires { requires C::can_spread; }</code> que clang évaluait à vrai, et l'option retombait sans bruit sur le chemin habituel. "
      "Remplacé par une petite fonction ( " + pg.source( "src/sdot/include/sdot/sdotplan/Solve.h", "constexpr bool spreadable", text = "spreadable" ) + " ), et le solveur dit maintenant dans sa trace quand l'option est demandée mais impossible. Les chiffres ci-dessous sont tous d'après la correction." )

pg.h2( "Contre sdot, 1e4 graines" )
pg.p( "Matrices ( temps ), 2 tirages, lmo. sdot : la bibliothèque telle qu'elle est ( continuation, surprise ). « murs » : la largeur suit les déplacements de murs pondérés par les coefficients ( la règle d'hier ) ; « cellules » : chaque cellule compte autant, par son mur le plus déplacé." )
pg.table( [ "cible", "sdot", "schéma, murs", "schéma, cellules" ], [
    [ "mixte", "<span class=bad>✗ stagne · ✗ stagne</span>", "106 ( 89 s ) · 126 ( 131 s )", "102 ( 88 s ) · 109 ( 110 s )" ],
    [ "pixels en amas", "<span class=bad>✗ 600 · ✗ 600</span>", "73 ( 112 s ) · 66 ( 92 s )", "64 ( 99 s ) · 57 ( 84 s )" ],
    [ "filaments", "144 ( 31 s ) · 137 ( 32 s )", "75 ( 34 s ) · 84 ( 36 s )", "83 ( 37 s ) · 78 ( 30 s )" ],
    [ "bosses", "<b>59 ( 10 s ) · 56 ( 9 s )</b>", "126 ( 61 s ) · 218 ( 74 s )", "132 ( 66 s ) · 114 ( 51 s )" ] ] )
pg.p( "Le temps est presque tout dans les balayages : environ 4 par matrice ( la densité floutée pour la matrice, une seconde fois quand des cellules ont été relevées, puis 1 à 3 essais de pas sur la densité exacte ), contre 1,6 pour sdot. "
      "J'ai déjà retiré une remesure inutile ( la masse exacte après relèvement : 5 → 3,9 balayages par matrice, mêmes itérations ). "
      "La règle « cellules » est un peu devant à 1e4, mais derrière à 1000 graines sur la cible mixte ( 112–115 contre 66–74 ) : je garde « murs » par défaut." )

pg.h2( "Plus loin : 3e4 et 1e5" )
pg.table( [ "cible", "3e4", "1e5" ], [
    [ "mixte ( 1024² )", "79 · 86 ( cellules ), 93 · 102 ( murs )", "pas mesuré depuis la correction" ],
    [ "filaments ( 512² )", "<span class=bad>✗ 300 · ✗ 300</span>", "✗ ( avant la correction )" ],
    [ "bosses ( 512² )", "<span class=bad>✗ 300 · ✗ 300</span>", "✗ ( avant )" ] ] )
pg.p( "Sur les bosses à 1e4, rien ne change le nombre de matrices : oubli 0.8 ( 144 ), plancher 0.1 ( 141 ), seuil d'écrasement 0.1 ( 124 ), terme de Voronoï ×0.1 ( 143 ), départ 0.5 ( 161 ), pas plus strict ( 144 ) ; sans terme de Voronoï pour les cellules relevées, la résolution linéaire échoue. "
      "La croissance avec n est donc dans la structure du schéma. Ce que je vois dans les traces : à 3e4, 3000 cellules sur 30 000 se vident et sont relevées à chaque itération, pendant des centaines d'itérations. "
      "Les bosses et les filaments sont des images 512² : à 3e4 graines, la bosse la plus étroite met ~24 cellules par pixel ; en 2048² les bosses passent à 3e4 ( 145 matrices ), mais 12 minutes. "
      "sdot, lui, traite ce cas par ses rampes ( la « surprise » ), que le schéma n'a pas." )

pg.question( "Et ensuite ?", "La cible mixte et les pixels en amas sont là où le schéma apporte quelque chose ; à 1e5 ils demandent une image 2048² ( une cellule par pixel ), donc des balayages plus lourds. "
             "Comprendre les cellules qui se vident en boucle est la vraie question de fond, mais sans piste claire. Réduire les balayages ( le premier essai de pas, la seconde mesure floutée ) vaut pour tous les cas.",
             0, [ "Mesurer mixte et pixels à 1e5 ( 2048² ) contre sdot, sur lmo", "Réduire les balayages par matrice", "Chercher pourquoi des cellules se vident en boucle ( bosses à 3e4 )", "Commiter l'option éteinte telle quelle, tests relancés", "Rien, on s'arrête là" ] )
pg.ask()
pg.write()
