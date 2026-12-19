"""The page of the fifth round: why cells go empty again and again ( bumps at 3e4 ), from the dump of `dump_run.py` and the runs of
2026-12-18 on lmo, copied here."""

from report import ROOT, Page

pg = Page( ROOT / "rapports/matrice-etalee-5.view", "Les cellules qui se vident en boucle" )
pg.brief( "<b>Ta question</b> : non, le pas ne cherche plus à empêcher les cellules de se vider. Il est choisi sur la pente du dual seulement ; une cellule vidée est relevée ensuite. L'interdire avait été essayé ( 1000 graines, prototype ) : pas de 1e-3 à 3e-2, rien ne convergeait.<br>"
          "<b>Ce que j'ai trouvé</b> : les cellules relevées <b>s'empilent sur les mêmes centres de pixel</b>. À l'itération 20, 8357 cellules sur 1307 points, jusqu'à 57 sur un point ; seules 12 à 16 % tiennent leur point, les autres sont recouvertes par leurs voisines relevées en même temps.<br>"
          "<b>Mais corriger ça n'aide pas</b> : un relèvement tour à tour, chaque pixel n'acceptant que ce que sa masse peut nourrir, fait pire ( bosses 1e4 : 146 et ✗ au lieu de 126 et 218 ). L'empilement est un symptôme. Je n'ai pas de cause plus profonde vérifiée." )
pg.fold( "Rappel : le schéma", "<p>Direction \\(d = M_\\sigma^{-1}(\\nu - a)\\) : \\(a\\) de la densité <b>exacte</b>, \\(M_\\sigma\\) de la densité floutée + plancher, plus le laplacien de Voronoï sur les murs des cellules écrasées. "
         "Pas accepté quand la pente du dual a perdu la moitié. Une cellule sans géométrie est relevée jusqu'à toucher le support ( un centre de pixel où la cible dépasse 1e-3 fois la moyenne ).</p>", key = "schema" )

pg.h2( "Ce que montre une résolution, itération par itération" )
pg.p( "Bosses, 3e4 graines, image 512², 80 itérations écrites ( " + pg.source( "experiments/spread_matrix/dump_run.py", text = "dump_run.py" ) + " ) :" )
pg.table( [ "itération", "pas", "largeur", "cellules relevées", "déjà relevées juste avant", "vides après le pas" ], [
    [ "1", "1", "0.18", "13 533", "0", "9 762" ], [ "5", "0.5", "0.052", "11 085", "4 823", "5 405" ], [ "20", "0.55", "5.6e-4", "8 357", "4 494", "4 238" ],
    [ "40", "0.54", "4.1e-4", "4 358", "1 440", "1 520" ], [ "60", "0.27", "2.7e-4", "5 597", "2 264", "1 307" ], [ "79", "0.58", "2.6e-4", "3 117", "541", "1 257" ] ] )
pg.p( "Toute cellule de masse nulle est une cellule sans géométrie ( relevée ). 3000 cellules ont été relevées 20 fois ou plus en 80 itérations. Elles sont près du support ( distance médiane 0.08, contre 0.10 pour toutes )." )
pg.p( "<b>Ce n'est pas la direction</b> : pour 70 à 85 % des cellules relevées, la direction fait avancer leur mur contre la cellule qui tient le point touché ( \\(d_i > d_j\\) ), et la plupart de celles qui finissent vides sont parmi elles. "
      "<b>C'est l'empilement</b> : les points touchés sont au cœur des bosses ( densité médiane 100 fois la moyenne, ~24 cellules par pixel ), et des dizaines de cellules relevées en même temps visent le même centre de pixel :" )
pg.table( [ "itération", "relevées", "points distincts", "max sur un point", "tiennent leur point après le relèvement" ], [
    [ "5", "11 085", "2 822", "302", "16 %" ], [ "20", "8 357", "1 307", "57", "12 %" ], [ "40", "4 358", "896", "25", "16 %" ], [ "60", "5 597", "813", "36", "11 %" ] ] )

pg.h2( "La correction essayée" )
pg.p( "Relever les cellules tour à tour, chacune sur le point qui lui coûte le moins parmi les pixels qui ont encore de la place ( la masse du pixel divisée en cibles ) :" )
pg.table( [ "bosses", "relèvement d'un coup", "tour à tour" ], [ [ "1000", "26 · 27", "22 · 29" ], [ "1e4", "126 · 218", "146 · ✗ 300" ], [ "3e4", "✗ ( erreur 14 )", "✗ ( erreur 800 )" ] ] )
pg.p( "Pire. Les cellules ne s'empilent plus, mais la convergence se dégrade : ce n'était pas le frein. "
      "Une hypothèse que je n'ai pas vérifiée : à ~24 cellules par pixel, l'image 512² est dans le régime où sdot a besoin de ses rampes ( la « surprise » ) — la masse exacte saute quand un mur traverse un bord de pixel, la pente du dual aussi, et le pas se règle sur du bruit. "
      "Ce qui va dans ce sens : les mêmes bosses en 2048² ( une à deux cellules par pixel ) convergent à 3e4 ( 145 matrices ). Ce qui va contre : la cible mixte ( 1024², pixels-diracs ) passe à 3e4." )

pg.question( "Et ensuite ?", "Tester l'hypothèse des rampes est direct : le schéma peut prendre la densité exacte avec les rampes de sdot ( déjà dans <code>Convolved::at( 0, eps )</code> ) pour le second membre et les essais de pas. "
             "Si elle tombe, je n'ai pas d'autre piste sur les bosses ; le schéma reste utile là où sdot échoue ( mixte, pixels en amas ).",
             0, [ "Tester les rampes sur la densité exacte ( bosses 1e4 et 3e4 )", "Laisser les bosses à sdot : mesurer mixte et pixels à 1e5 contre sdot", "Réduire les balayages par matrice", "Rien, on s'arrête là" ] )
pg.ask()
pg.write()
