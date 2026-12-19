"""The page of the sixth round: Hugo's two ideas against the cells that empty ( 2026-12-18 ), the step that keeps the cells and the
cells held harder, from the runs `hold-campaign` and `hold-capped` of `campaign_hold.py` on lmo, copied here."""

from report import ROOT, Page

pg = Page( ROOT / "rapports/matrice-etalee-6.view", "Garder les cellules : le pas et le blocage" )
pg.brief( "<b>Tes deux idées, mesurées dans le C++ sur lmo</b> :<br>"
          "• <b>le pas qui garde les cellules</b> ( comme sdot, sur la densité exacte ) : aucune résolution ne converge, même à 1000 graines ( 300 matrices, erreur 6 à 19 ), et une matrice coûte 16 à 25 balayages au lieu de 4 ;<br>"
          "• <b>les cellules qui se vident bloquées par un L plus fort</b> : sans plafond, le solveur linéaire échoue partout ; plafonné ( 2 ou 4 fois le laplacien de Voronoï ), c'est au mieux équivalent : mixte 1e4 97–98 matrices au lieu de 114, bosses 1e4 3 sur 8 au lieu de 2 sur 2, et bosses et filaments à 3e4 échouent toujours ( erreur 17 à 21, comme sans blocage ).<br>"
          "Aucune ne lève le blocage à 3e4. L'hypothèse des rampes ( page précédente ) n'est toujours pas testée." )
pg.fold( "Rappel : le schéma", "<p>Direction \\(d = M_\\sigma^{-1}(\\nu - a)\\) : \\(a\\) de la densité <b>exacte</b>, \\(M_\\sigma\\) de la densité floutée + plancher, plus le laplacien de Voronoï sur les murs des cellules écrasées. "
         "Pas accepté quand la pente du dual a perdu la moitié. Une cellule sans géométrie est relevée jusqu'à toucher le support ( un centre de pixel où la cible dépasse 1e-3 fois la moyenne ).</p>", key = "schema" )

pg.h2( "Le pas qui garde les cellules" )
pg.p( "Ce que j'ai codé ( " + pg.source( "src/sdot/include/sdot/sdotplan/spread/SpreadNewton.h", "floor_crossing" ) + " ) : un pas est refusé si une cellule qui tient de la masse tombe sous <code>keep × min( a, ν )</code> ( densité exacte ). "
      "On recule alors au croisement estimé linéairement ( ×0.9, entre t/16 et t/2 ), et le premier pas qui respecte le plancher est pris, comme dans sdot. Chaque itération repart de t = 1 : un petit pas est bien suivi de pas plus grands si la direction suivante le permet." )
pg.table( [ "bosses 1000", "sans plancher", "keep = 0.02", "keep = 0.1", "keep = 0.5" ], [
    [ "graine 0", "26 matrices, 95 balayages", "✗ 300, 7631 balayages, erreur 13", "✗ 300, 7683 balayages, erreur 16 ( avec blocage )", "✗ 300, 5740 balayages, erreur 16" ],
    [ "graine 1", "27 matrices, 96 balayages", "✗ 300, 6956 balayages, erreur 5.8", "—", "✗ 300, 4739 balayages, erreur 19" ] ] )
pg.p( "<b>Pourquoi ça marche dans sdot et pas ici</b>, ce que j'en comprends ( pas vérifié pas à pas : je n'ai pas tracé les pas un par un ) : sdot part d'un point admissible, où toutes les cellules tiennent de la masse, et son échelle de largeurs garde ce point admissible d'un barreau à l'autre. "
      "Ici le second membre est la cible exacte dès le départ : au premier diagramme, sur les bosses à 3e4, 13 533 cellules sur 30 000 n'ont rien, et beaucoup d'autres tiennent une miette. "
      "Un plancher relatif à ce qu'elles tiennent bloque alors le pas sur des milliers de cellules minuscules. Avec 20 à 25 balayages par matrice, le pas est refusé presque à chaque fois, et le résidu ne descend plus." )

pg.h2( "Les cellules qui se vident, bloquées plus fort" )
pg.p( "Ce que j'ai codé ( " + pg.source( "src/sdot/include/sdot/sdotplan/spread/SpreadRules.h", "struct Blocking" ) + " ) : une force par cellule, multipliée par <code>grow</code> quand la cellule se vide ( un pas lui a pris plus de 90 % de sa masse, ou elle a été relevée ), par <code>decay</code> = 0.5 sinon. "
      "Ses murs de Voronoï comptent cette force fois le laplacien de Voronoï dans la matrice. Avec <code>ring</code>, ses voisines aussi, à moitié." )
pg.p( "<b>Sans plafond, le solveur linéaire échoue</b> partout, en 14 à 119 matrices : une cellule qui se revide voit sa force passer à 4, 16, 64…, et la matrice devient inutilisable. "
      "<b>Bloquer les cellules relevées ne sert à rien</b> : une cellule relevée touche tout juste la cible ; tenue à ses voisines, elle reste à cette limite et ne regagne rien ( bosses 1000 : le résidu stagne à 20 ). D'où les variantes plafonnées, avec ou sans les cellules relevées :" )
pg.table( [ "cas", "sans blocage", "≤ 2, sans les relevées", "≤ 2", "≤ 4, sans les relevées", "≤ 4" ], [
    [ "bosses 1000 ( Mac )", "26 · 27", "24 · 31", "—", "79 · 97", "31 · 37" ],
    [ "bosses 1e4", "121 · 127", "✗ ( 3.4 ) · 112", "✗ ( 2.0 ) · ✗ ( 4.6 )", "✗ ( 3.8 ) · 179", "✗ ( 4.8 ) · 149" ],
    [ "bosses 3e4", "✗ ( 18 )", "✗ ( 19 )", "✗ ( 20 )", "✗ ( 17 )", "✗ ( 17 )" ],
    [ "filaments 3e4", "✗ ( 29 )", "✗ ( 21 )", "—", "✗ ( 20 )", "—" ],
    [ "mixte 1e4", "114", "98", "—", "97", "—" ] ] )
pg.p( "Matrices jusqu'à la convergence ( max |a/ν − 1| ≤ 1e-3 ) ; ✗ : 300 matrices sans converger, erreur relative finale entre parenthèses. Une ou deux graines par cas : la mixte à 1e4 n'a qu'un tirage, l'écart de 114 à 97 est du même ordre que d'un tirage à l'autre ( 106 à 126 la dernière fois )." )
pg.p( "Les grandeurs qui changent avec le blocage, à 3e4, ne bougent pas : l'erreur reste vers 20, comme sans lui. Les cellules qui se vident ne sont donc pas, seules, ce qui arrête la convergence à cette échelle — ce que montrait déjà le relèvement tour à tour." )

pg.question( "Et ensuite ?", "Les rampes restent la seule piste non testée qui explique pourquoi 512² échoue à 3e4 et 2048² passe : elles s'essaient sans toucher au reste ( <code>Convolved::at( 0, eps )</code> pour le second membre et les essais de pas ). "
             "Le plancher absolu de sdot ( la moitié de la plus petite masse ) n'a de sens qu'avec un départ où toutes les cellules tiennent de la masse : il faudrait commencer sur la densité floutée, ce qui revient à réintroduire un barreau.",
             0, [ "Tester les rampes sur la densité exacte ( bosses 1e4 et 3e4 )", "Partir d'un point admissible ( un barreau flouté ) et garder ensuite les cellules comme sdot", "Laisser les bosses à sdot : mesurer mixte et pixels à 1e5 contre sdot", "Rien, on s'arrête là" ] )
pg.ask()
pg.write()
