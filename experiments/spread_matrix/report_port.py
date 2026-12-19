"""The page of the third round: the plain laplacian ( Hugo's question ), the port into the C++ Newton, the first measures at scale.
The numbers are those of the runs of 2026-12-17 ( `library.py`, `try_cpp.py`, `fill_in.py`, `campaign_plain_l.sh` ), copied here."""

from report import ROOT, Page

pg = Page( ROOT / "rapports/matrice-etalee-3.view", "L tout court, et le portage en C++" )
pg.brief( "<b>L tout court suffit</b>, à condition de le mettre seulement autour des cellules écrasées : aussi bon que \\(L D^{-1} L\\), et la matrice n'a presque aucune entrée de plus ( +3 à +13 % en moyenne, 0 à la fin, contre ×3 pour le carré ).<br>"
          "<b>Le portage dans le Newton C++</b> ( option <code>Tuning( spread_matrix = True )</code>, CPU, 2D, image de degré 0 ) retrouve le prototype jusqu'à 4000 graines.<br>"
          "<b>Mais il ne tient pas l'échelle</b> : 146 matrices à 1e4 graines sur les bosses, et à 3e4 comme à 1e5, aucun cas ne converge en 300. Je pense savoir pourquoi ( la largeur descend trop vite ), mais ce n'est pas encore vérifié. Rien n'est commité." )
pg.fold( "Rappel : le schéma", "<p>Direction \\(d = M_\\sigma^{-1}(\\nu - a)\\) : \\(a\\) vient de la densité <b>exacte</b>, \\(M_\\sigma\\) de la densité floutée de \\(\\sigma\\) avec un plancher de 1 %, plus le laplacien de Voronoï ( densité uniforme ) sur les murs des cellules écrasées. "
         "Pas accepté dès que la pente du dual a perdu la moitié. Largeur : le max des déplacements de murs demandés, oubliés de moitié à chaque itération. Une cellule qui disparaît est relevée jusqu'à retoucher le support.</p>", key = "schema" )

pg.h2( "Ta question : L tout court ?" )
pg.p( "Matrices par tirage ( tirages de réglage ; 1000 graines sauf mention ) :" )
pg.table( [ "terme ajouté", "mixte", "pixels en amas", "bosses", "bosses 4000", "filaments", "filaments 4000" ], [
    [ "\\(L D^{-1} L\\) ( le carré )", "72 · 72", "36 · 43", "24 · 32", "48", "26 · 27", "50" ],
    [ "L partout, ×1", "70 · 82", "37 · 36", "25 · 36", "74", "27 · 22", "50" ],
    [ "L partout, ×10", "76 · 100", "54 · 55", "37 · 46", "83", "36 · 35", "60" ],
    [ "L sur le diagramme courant", "échoue presque partout", "", "", "", "", "" ],
    [ "<b>L autour des cellules écrasées</b>", "64 · 65", "51 · 37", "21 · 29", "62", "25 · 23", "43" ] ] )
pg.p( "Ce qui compte n'est pas de lisser mais de <b>rendre des voisins aux cellules écrasées</b> : le même L posé sur le diagramme courant ( zéro entrée de plus ) échoue, parce qu'une cellule disparue n'y a plus de murs. "
      "Posé sur le graphe de Voronoï, et seulement sur les murs d'une cellule qui a moins de 30 % de sa cible dans la densité floutée, il fait aussi bien que le carré." )
pg.p( "Remplissage ( entrées de la matrice ajoutée / entrées de M, le long d'une résolution ; max · moyenne · fin ) :" )
pg.table( [ "cas", "carré", "L partout", "L, cellules écrasées" ], [
    [ "mixte 1000", "3.34 · 2.89 · 2.87", "1.44 · 1.23 · 1.22", "1.39 · 1.03 · 1.00" ],
    [ "mixte 4000", "3.92 · 2.99 · 2.96", "1.65 · 1.25 · 1.24", "1.59 · 1.03 · 1.00" ],
    [ "bosses 4000", "4.80 · 3.03 · 2.89", "1.96 · 1.21 · 1.13", "1.88 · 1.10 · 1.00" ],
    [ "filaments 4000", "6.52 · 3.23 · 3.04", "2.70 · 1.44 · 1.37", "2.69 · 1.13 · 1.00" ] ] )
pg.p( "C'est donc ce terme-là que j'ai porté." )

pg.h2( "Le portage" )
pg.p( "Trois fichiers courts à côté du Newton, et un branchement dans " + pg.source( "src/sdot/include/sdot/sdotplan/Solve.h", "run_spread", text = "Solve.h" ) + " :" )
pg.table( [ "fichier", "rôle" ], [
    [ pg.source( "src/sdot/include/sdot/sdotplan/spread/SpreadNewton.h", "struct SpreadNewton", text = "spread/SpreadNewton.h" ), "la boucle : matrice floutée, direction, recherche du pas sur la pente du dual" ],
    [ pg.source( "src/sdot/include/sdot/sdotplan/spread/SpreadMatrix.h", "struct SpreadMatrix", text = "spread/SpreadMatrix.h" ), "murs du diagramme courant + murs de Voronoï des cellules écrasées ( passés à <code>Laplacian::assemble</code> sans copie )" ],
    [ pg.source( "src/sdot/include/sdot/sdotplan/spread/SpreadRules.h", "struct WidthRule", text = "spread/SpreadRules.h" ), "la largeur, le besoin de voisins, la recherche du pas" ],
    [ pg.source( "src/sdot/include/sdot/sdotplan/spread/EmptyCells.h", "struct EmptyCells", text = "spread/EmptyCells.h" ), "le relèvement des cellules disparues" ] ] )
pg.p( "Le flou : les trois filtres boîte de " + pg.source( "src/sdot/include/sdot/grid/BlurValues.h", "blur_image_values", text = "grid/BlurValues.h" ) + ", déjà là ; le coût ne dépend pas de la largeur. "
      "Le relèvement, qui parcourait tout le support pour chaque cellule vide dans le prototype, devient : chaque pixel du support trouve sa cellule en marchant sur les murs depuis celle de son voisin, puis, pour chaque cellule vide, une dichotomie par ligne de pixels ( la fonction y est convexe ). "
      "Sans lui, les bosses prennent 140 à 190 matrices au lieu de 25." )
pg.p( "<b>Contre le prototype</b> ( mêmes tirages, matrices ) :" )
pg.table( [ "cas", "prototype Python", "C++" ], [
    [ "bosses 1000", "21 · 29 · 23", "26 · 27 · 25" ], [ "filaments 1000", "25 · 23 · 26", "24 · 23 · 26" ], [ "mixte 1000", "64 · 65 · 65", "68 · 73 · 69" ],
    [ "pixels en amas 1000", "51 · 37 · 32", "49 · 40 · 50" ], [ "bosses 4000", "55 · 52", "61 · 59" ], [ "filaments 4000", "47 · 45", "46 · 43" ] ] )
pg.p( "Les tests existants n'ont <b>pas</b> été relancés ( l'option est éteinte par défaut, mais le découpage de <code>run_stage</code> dans Solve.h touche le chemin habituel )." )

pg.h2( "À l'échelle : ça ne tient pas" )
pg.table( [ "cas", "1e4", "3e4", "1e5" ], [
    [ "bosses ( 512² )", "146 matrices, 27 s", "✗ ( 300 )", "✗ ( 300 )" ], [ "filaments ( 512² )", "79, 14 s", "✗", "✗" ], [ "mixte ( 1024² )", "99, 33 s", "98, 52 s", "✗" ] ] )
pg.p( "Ce que montre la trace des bosses à 3e4 : au départ presque toutes les cellules sont loin ( 13 000 puis 25 000 vides sur 30 000 ), mais la largeur est divisée par deux à chaque itération et tombe à 1e-3 en dix itérations, quand l'erreur relative vaut encore 300. "
      "Ensuite 3000 cellules se vident et sont relevées à chaque itération, et l'erreur baisse à peine. "
      "Mon explication : la largeur suit la moyenne des déplacements de murs <b>pondérée par les coefficients de M</b>, donc par les cellules déjà dans les bosses, qui bougent peu ; les cellules loin, aux murs presque nuls, ne comptent pas. À 1000 graines l'équilibre était différent. "
      "Une image plus fine ( bosses en 2048², moins de cellules par pixel ) converge à 3e4, mais en 145 matrices et 12 minutes : ce n'est pas la cause principale." )
pg.p( "sdot tel qu'il est n'a pas encore été mesuré sur ces mêmes tirages à 1e4–1e5." )
pg.question( "Et ensuite ?", "La première piste attaque la cause que je soupçonne : une largeur qui suit les cellules encore loin, par exemple les déplacements pondérés par cellule plutôt que par coefficient, ou bornée par la part de masse mal placée. Elle se teste vite en C++ ( une minute par cas à 1e4 ).",
             0, [ "Corriger la règle de largeur, puis mesurer contre sdot de 1e4 à 1e5", "D'abord relancer les tests existants et commiter l'option éteinte", "Revenir au prototype Python pour étudier la règle à 1e4", "Rien, on s'arrête là" ] )
pg.ask()
pg.write()
