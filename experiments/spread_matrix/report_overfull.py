"""The page of the eighth round ( 2026-12-19 ): the cells too full that a step empties, at 3e4, who takes their pixels, and the matrix
on `max( exact, blurred + floor )` -- runs `overfull-*` ( `overfull.py` ) and `hold-max` ( `campaign_hold.py max` ) on lmo, copied here."""

from report import ROOT, Page

pg = Page( ROOT / "rapports/matrice-etalee-8.view", "Qui vide les cellules trop pleines" )
pg.brief( "<b>Vérifié à 3e4</b> ( bosses ) : un pas vide entièrement 85 à 97 % des cellules qui tiennent plus de 3 fois leur cible ; elles font ~60 % des cellules vidées.<br>"
          "<b>Mais la matrice n'y est pour rien</b> : sur <i>max( exacte, floutée + plancher )</i>, mêmes chiffres, et les mêmes échecs à 3e4.<br>"
          "<b>Ce qui les vide : les cellules relevées</b>. 90 à 97 % de la masse qu'elles perdent part dans une cellule qui venait d'être relevée, et à très peu d'entre elles : à l'itération 45, les pixels de 867 cellules vidées vont à 49 cellules. "
          "Une cellule relevée touche la cible en un point ; sa direction lui demande ν avec une matrice qui ne la voit que par ses murs de Voronoï, elle monte d'un coup et avale le cœur de la bosse. Au tour suivant, ce sont les avalées qu'on relève." )
pg.fold( "Rappel : le schéma", "<p>Direction \\(d = M_\\sigma^{-1}(\\nu - a)\\) : \\(a\\) de la densité <b>exacte</b>, \\(M_\\sigma\\) de la densité floutée + plancher, plus le laplacien de Voronoï sur les murs des cellules écrasées. "
         "Pas accepté quand la pente du dual a perdu la moitié. Une cellule sans géométrie est relevée jusqu'à toucher le support ( un centre de pixel où la cible dépasse 1e-3 fois la moyenne ).</p>", key = "schema" )

pg.h2( "Les cellules vidées, selon leur remplissage avant le pas" )
pg.p( "Bosses, 3e4 graines, image 512², 60 itérations écrites ( " + pg.source( "experiments/spread_matrix/overfull.py", text = "overfull.py" ) + " ). Vidée : elle tenait de la masse et n'en tient plus après le pas. Entre parenthèses, la part des cellules de cette classe que le pas vide." )
pg.table( [ "itération", "a/ν < 0.1", "0.1 – 1", "1 – 3", "3 – 10", "> 10" ], [
    [ "5", "1272 ( 19 % )", "1579 ( 25 % )", "1875 ( 51 % )", "1120 ( 65 % )", "390 ( 81 % )" ],
    [ "23", "511 ( 56 % )", "873 ( 6 % )", "1127 ( 19 % )", "1097 ( 83 % )", "165 ( 90 % )" ],
    [ "41", "390 ( 49 % )", "923 ( 6 % )", "1082 ( 15 % )", "1011 ( 85 % )", "110 ( 97 % )" ],
    [ "59", "305 ( 46 % )", "926 ( 6 % )", "1095 ( 14 % )", "952 ( 86 % )", "84 ( 95 % )" ] ] )
pg.p( "Une cellule à sa cible ( 0.1 à 1 ) est rarement vidée ; une cellule trop pleine l'est presque toujours." )

pg.h2( "La matrice sur max( exacte, floutée + plancher )" )
pg.p( "Option <code>max</code> ( " + pg.source( "src/sdot/include/sdot/sdotplan/convolved/Image.h", "at_least_exact" ) + " ) : la densité de la matrice ne descend jamais sous la vraie, les sommets des bosses sont vus." )
pg.table( [ "cas", "matrice actuelle", "max( exacte, floutée + plancher )" ], [
    [ "bosses 1000", "26 · 27", "24 · 28" ], [ "bosses 1e4", "121 · 127", "140 · 103" ], [ "bosses 3e4", "✗ ( 18 )", "✗ ( 19 )" ],
    [ "filaments 1e4", "75 – 84", "81" ], [ "filaments 3e4", "✗ ( 29 )", "✗ ( 32 )" ], [ "mixte 1e4", "114", "118" ], [ "pixels en amas 1e4", "66 – 73", "80" ] ] )
pg.p( "Rien ne change, et le comptage des cellules vidées non plus ( 3e4, même tableau à quelques % près ). Mon explication de la page 7 ( la matrice sous-estime la densité au sommet ) était fausse." )

pg.h2( "Qui prend leurs pixels" )
pg.p( "Pour les cellules trop pleines ( a > 3ν ) que le pas vide : à qui vont leurs pixels après le pas ( diagramme de puissance recalculé sur les centres de pixel, en masse ) :" )
pg.table( [ "itération", "cellules vidées", "à une cellule relevée à cette itération", "à une autre", "nombre de cellules qui les prennent" ], [
    [ "5", "1510", "68 %", "32 %", "1422" ], [ "15", "1422", "90 %", "10 %", "270" ], [ "25", "1259", "92 %", "8 %", "155" ],
    [ "35", "1176", "88 %", "12 %", "101" ], [ "45", "867", "97 %", "3 %", "49" ], [ "55", "897", "94 %", "6 %", "30" ] ] )
pg.p( "Quelques dizaines de cellules relevées avalent chacune le contenu de 10 à 30 cellules trop pleines. C'est la boucle de la page 5, vue de l'autre côté : "
      "une cellule relevée n'a pas de masse, sa ligne de matrice n'est faite que de ses murs de Voronoï ( densité uniforme, faible ), et elle demande ν : sa direction est énorme. "
      "Au pas, elle monte au-dessus de tout le cœur de la bosse, où la vraie densité est 100 fois la moyenne. Les cellules avalées sont relevées au tour suivant, et ainsi de suite. "
      "Ce n'est pas vérifié sur les filaments, ni à 1e4 où ça converge quand même." )

pg.question( "Et ensuite ?", "Il faut empêcher une cellule de prendre d'un coup bien plus que sa cible. "
             "Le plus direct réutilise la recherche de pas déjà écrite : refuser un pas où une cellule dépasse <i>K × max( sa masse, ν )</i> ( K ≈ 4 ), comme on refusait celui qui vidait ; il bride les cellules relevées sans toucher aux autres. "
             "Plus juste mais plus long à écrire : placer chaque cellule relevée sur son propre poids, avec les autres fixes, pour qu'elle prenne ν dans la densité exacte ( une recherche 1D par cellule, sur ses voisines seulement ).",
             0, [ "Plafond de masse dans la recherche du pas ( bosses et filaments, 1e4 et 3e4 )", "Relever chaque cellule à sa masse ν ( recherche 1D locale )", "Laisser les bosses à sdot : mesurer mixte et pixels à 1e5 contre sdot", "Rien, on s'arrête là" ] )
pg.ask()
pg.write()
